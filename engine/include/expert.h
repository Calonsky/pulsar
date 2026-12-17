/* expert.h — Disk-streaming MoE expert cache with LFRU eviction.
 *
 * The expert cache keeps a subset of MoE expert weight triples (gate/up/down)
 * in a hot-tier (RAM or VRAM). Cold experts are streamed from disk on demand
 * via pread(). An LFRU (Least-Frequently/Recently Used) policy promotes hot
 * experts and evicts cold ones automatically.
 *
 * Architecture:
 *
 *   ┌──────────────────────────────────────────┐
 *   │  ExpertCache (slab-based, thread-safe)   │
 *   │  ┌─────────────────────────────────────┐ │
 *   │  │  Slot 0: layer=2, eid=7  (resident) │ │
 *   │  │  Slot 1: layer=2, eid=11 (resident) │ │
 *   │  │  Slot 2: (empty)                    │ │
 *   │  │  ...                                │ │
 *   │  └─────────────────────────────────────┘ │
 *   └──────────────────────────────────────────┘
 *         │  miss: pread from GGUF            │
 *         └──────────────────────────────────→│
 *                                             │ promote + evict via LFRU
 *
 * Usage:
 *   ExpertCache *ec = expert_cache_create(&cfg);
 *   ExpertView ev;
 *   if (expert_lookup(ec, layer, eid, &ev) == 0) {
 *       matmul_q(..., ev.gate_data, ...);
 *       expert_release(ec, &ev);
 *   }
 *   expert_cache_destroy(ec);
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#ifndef PULSAR_EXPERT_H
#define PULSAR_EXPERT_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#ifdef __linux__
#  define _GNU_SOURCE
#  include <fcntl.h>   /* posix_fadvise */
#endif

#include "gguf.h"
#include "quant.h"

/* ── Expert dimensions ──────────────────────────────────────────────── */
typedef struct {
    int64_t  hidden;      /* input dimension */
    int64_t  inter;       /* intermediate (gate/up output) dimension */
    ggml_type type;       /* quantization of expert weights */
} ExpertShape;

/* ── View of one resident expert ─────────────────────────────────────── */
typedef struct {
    int     layer;
    int     eid;
    void   *gate_data;    /* [inter × hidden] quantized */
    void   *up_data;      /* [inter × hidden] */
    void   *down_data;    /* [hidden × inter] */
    void   *_slot;        /* opaque lease token; NULL if copy (not cached) */
} ExpertView;

/* ── Cache slot ───────────────────────────────────────────────────────── */
typedef struct {
    int      layer;
    int      eid;
    int      pinned;      /* active lease count */
    int      loading;     /* 1 while pread in flight — never evict or reuse */
    uint32_t heat;        /* access frequency (LFRU numerator) */
    uint32_t last_clock;  /* clock tick of last access */
    void    *gate_data;
    void    *up_data;
    void    *down_data;
    int64_t  slot_bytes;
} ExpertSlot;

/* ── Cache configuration ─────────────────────────────────────────────── */
typedef struct {
    const gguf_ctx *g;      /* GGUF context (for pread) */
    ExpertShape     shape;
    int             n_layers;
    int             n_experts;
    int             n_slots;    /* max resident experts (0 = compute from ram_bytes) */
    size_t          ram_bytes;  /* budget (0 = use n_slots directly) */
    /* Name patterns: e.g. "blk.%d.ffn_gate_exps.%d" for layer, expert.
     * Leave NULL to use the default Llama/Qwen naming. */
    const char     *gate_pattern; /* printf pattern(layer, eid) → tensor name */
    const char     *up_pattern;
    const char     *down_pattern;
} ExpertCacheConfig;

/* ── Cache handle ─────────────────────────────────────────────────────── */
typedef struct {
    ExpertCacheConfig cfg;
    ExpertSlot      *slots;
    int              n_slots;
    uint32_t         clock;
    pthread_mutex_t  mu;
    /* stats */
    uint64_t hits, misses, evictions, bytes_read;
} ExpertCache;

/* ── LFRU helpers (from colibri's tier.h, Apache-2.0) ──────────────── */
static inline uint64_t _lfru_score(uint32_t heat, uint32_t last, uint32_t clock) {
    uint32_t age = clock - last, recent = age < 255 ? 255 - age : 0;
    return ((uint64_t)heat << 8) | recent;
}

static int _lfru_pick_evict(const ExpertSlot *slots, int n, int *out_slot) {
    int best = -1;
    uint64_t best_score = UINT64_MAX;
    uint32_t clock = 0;
    for (int i = 0; i < n; i++) if (slots[i].eid >= 0) clock = slots[i].last_clock > clock ? slots[i].last_clock : clock;
    for (int i = 0; i < n; i++) {
        /* never evict: pinned (active lease), loading (pread in flight), or empty */
        if (slots[i].eid < 0 || slots[i].pinned > 0 || slots[i].loading) continue;
        uint64_t s = _lfru_score(slots[i].heat, slots[i].last_clock, clock);
        if (s < best_score) { best_score = s; best = i; }
    }
    if (out_slot) *out_slot = best;
    return best >= 0 ? 0 : -1;
}

/* ── Tensor name resolution ───────────────────────────────────────────── */
static void _expert_name(char *out, size_t sz, const char *pat, int layer, int eid) {
    if (pat) {
        snprintf(out, sz, pat, layer, eid);
    } else {
        /* Default Llama/Qwen pattern: blk.L.ffn_gate_exps.E */
        /* also try MoE-specific Qwen3: model.layers.L.mlp.experts.E.gate_proj */
        snprintf(out, sz, "blk.%d.ffn_gate_exps.%d", layer, eid);
    }
}
static void _expert_name_up(char *out, size_t sz, const char *pat, int layer, int eid) {
    if (pat) { snprintf(out, sz, pat, layer, eid); return; }
    snprintf(out, sz, "blk.%d.ffn_up_exps.%d", layer, eid);
}
static void _expert_name_down(char *out, size_t sz, const char *pat, int layer, int eid) {
    if (pat) { snprintf(out, sz, pat, layer, eid); return; }
    snprintf(out, sz, "blk.%d.ffn_down_exps.%d", layer, eid);
}

/* ── Load expert from GGUF into buffer ───────────────────────────────── */
static int _load_expert(const gguf_ctx *g, const ExpertCacheConfig *cfg,
                        int layer, int eid,
                        void **gate_out, void **up_out, void **down_out,
                        int64_t *bytes_out) {
    char gname[256], uname[256], dname[256];
    _expert_name(gname, sizeof gname, cfg->gate_pattern, layer, eid);
    _expert_name_up(uname, sizeof uname, cfg->up_pattern, layer, eid);
    _expert_name_down(dname, sizeof dname, cfg->down_pattern, layer, eid);

    const gguf_tensor *tg = gguf_find(g, gname);
    const gguf_tensor *tu = gguf_find(g, uname);
    const gguf_tensor *td = gguf_find(g, dname);

    /* Some models pack all experts into a 3D tensor: blk.L.ffn_gate_exps [n_experts, inter, hidden] */
    char packed_g[256], packed_u[256], packed_d[256];
    snprintf(packed_g, sizeof packed_g, "blk.%d.ffn_gate_exps", layer);
    snprintf(packed_u, sizeof packed_u, "blk.%d.ffn_up_exps", layer);
    snprintf(packed_d, sizeof packed_d, "blk.%d.ffn_down_exps", layer);
    const gguf_tensor *tgp = tg ? NULL : gguf_find(g, packed_g);
    const gguf_tensor *tup = tu ? NULL : gguf_find(g, packed_u);
    const gguf_tensor *tdp = td ? NULL : gguf_find(g, packed_d);

    if (!tg && !tgp) return -1;

    int64_t gate_rows = cfg->shape.inter, hidden = cfg->shape.hidden;
    int64_t row_bytes_in  = ggml_row_bytes(cfg->shape.type, hidden);
    int64_t row_bytes_out = ggml_row_bytes(cfg->shape.type, gate_rows);
    int64_t gate_bytes = gate_rows * row_bytes_in;
    int64_t down_bytes = hidden   * row_bytes_out;

    *gate_out = malloc((size_t)gate_bytes);
    *up_out   = malloc((size_t)gate_bytes);
    *down_out = malloc((size_t)down_bytes);
    if (!*gate_out || !*up_out || !*down_out) {
        free(*gate_out); free(*up_out); free(*down_out);
        *gate_out = *up_out = *down_out = NULL;
        return -1;
    }

    int ok = 0;
    if (tg) {
        ok |= gguf_read(g, tg, 0, gate_rows, *gate_out);
        ok |= gguf_read(g, tu, 0, gate_rows, *up_out);
        ok |= gguf_read(g, td, 0, hidden, *down_out);
    } else if (tgp) {
        /* packed: row eid*inter .. (eid+1)*inter */
        ok |= gguf_read(g, tgp, (int64_t)eid * gate_rows, gate_rows, *gate_out);
        ok |= gguf_read(g, tup, (int64_t)eid * gate_rows, gate_rows, *up_out);
        ok |= gguf_read(g, tdp, (int64_t)eid * hidden,    hidden,    *down_out);
    }
    if (ok) {
        free(*gate_out); free(*up_out); free(*down_out);
        *gate_out = *up_out = *down_out = NULL;
        return -1;
    }

    *bytes_out = gate_bytes * 2 + down_bytes;
    return 0;
}

/* ── Create / destroy ─────────────────────────────────────────────────── */
static ExpertCache *expert_cache_create(const ExpertCacheConfig *cfg) {
    ExpertCache *ec = (ExpertCache *)calloc(1, sizeof *ec);
    if (!ec) return NULL;
    ec->cfg = *cfg;

    int n_slots = cfg->n_slots;
    if (!n_slots && cfg->ram_bytes) {
        /* estimate from bytes budget */
        int64_t gate_bytes = cfg->shape.inter * ggml_row_bytes(cfg->shape.type, cfg->shape.hidden);
        int64_t down_bytes = cfg->shape.hidden * ggml_row_bytes(cfg->shape.type, cfg->shape.inter);
        int64_t per_expert = gate_bytes * 2 + down_bytes;
        if (per_expert > 0) n_slots = (int)(cfg->ram_bytes / (size_t)per_expert);
    }
    if (n_slots < 1) n_slots = 1;
    if (n_slots > cfg->n_experts * cfg->n_layers)
        n_slots = cfg->n_experts * cfg->n_layers;

    ec->slots   = (ExpertSlot *)calloc((size_t)n_slots, sizeof *ec->slots);
    ec->n_slots = n_slots;
    for (int i = 0; i < n_slots; i++) { ec->slots[i].eid = -1; ec->slots[i].layer = -1; }
    pthread_mutex_init(&ec->mu, NULL);
    return ec;
}

static void expert_cache_destroy(ExpertCache *ec) {
    if (!ec) return;
    for (int i = 0; i < ec->n_slots; i++) {
        free(ec->slots[i].gate_data);
        free(ec->slots[i].up_data);
        free(ec->slots[i].down_data);
    }
    free(ec->slots);
    pthread_mutex_destroy(&ec->mu);
    free(ec);
}

/* ── Lookup (may load from disk) ──────────────────────────────────────── */
static int expert_lookup(ExpertCache *ec, int layer, int eid, ExpertView *ev) {
    memset(ev, 0, sizeof *ev);
    ev->layer = layer; ev->eid = eid;

    pthread_mutex_lock(&ec->mu);
    ec->clock++;

    /* Check if already resident */
    for (int i = 0; i < ec->n_slots; i++) {
        ExpertSlot *s = &ec->slots[i];
        if (s->layer == layer && s->eid == eid) {
            s->heat++;
            s->last_clock = ec->clock;
            s->pinned++;
            ev->gate_data = s->gate_data;
            ev->up_data   = s->up_data;
            ev->down_data = s->down_data;
            ev->_slot     = s;
            ec->hits++;
            pthread_mutex_unlock(&ec->mu);
            return 0;
        }
    }

    /* Miss: find an empty slot or evict */
    int slot = -1;
    for (int i = 0; i < ec->n_slots; i++) {
        if (ec->slots[i].eid < 0) { slot = i; break; }
    }
    if (slot < 0) {
        if (_lfru_pick_evict(ec->slots, ec->n_slots, &slot)) {
            /* all slots busy — load without caching (bypass) */
            pthread_mutex_unlock(&ec->mu);
            void *g, *u, *d; int64_t nb;
            if (_load_expert(ec->cfg.g, &ec->cfg, layer, eid, &g, &u, &d, &nb)) return -1;
            ev->gate_data = g; ev->up_data = u; ev->down_data = d; ev->_slot = NULL;
            ec->misses++;
            ec->bytes_read += (uint64_t)nb;
            return 0;
        }
        /* evict: drop existing data under lock */
        ExpertSlot *old = &ec->slots[slot];
        free(old->gate_data); free(old->up_data); free(old->down_data);
        old->gate_data = old->up_data = old->down_data = NULL;
        old->eid = old->layer = -1;
        ec->evictions++;
    }

    /* Reserve slot: keep eid=-1 so hit scans skip it; loading=1 blocks eviction */
    ExpertSlot *s = &ec->slots[slot];
    s->layer   = -1;
    s->eid     = -1;
    s->heat    = 0;
    s->loading = 1;
    s->pinned  = 0;
    pthread_mutex_unlock(&ec->mu);

    /* Hint OS to prefetch; pread will block on the actual bytes */
#if defined(__linux__) && defined(POSIX_FADV_WILLNEED)
    if (ec->cfg.g && ec->cfg.g->fds[0] >= 0) {
        const gguf_tensor *tg = gguf_find(ec->cfg.g, "blk.0.ffn_gate_exps");
        (void)tg; /* posix_fadvise issued per-tensor in _load_expert if added */
    }
#endif

    /* Load from disk (outside lock — slot protected by loading flag) */
    void *g, *u, *d; int64_t nb;
    if (_load_expert(ec->cfg.g, &ec->cfg, layer, eid, &g, &u, &d, &nb)) {
        pthread_mutex_lock(&ec->mu);
        s->loading = 0; s->eid = -1; s->layer = -1;
        pthread_mutex_unlock(&ec->mu);
        return -1;
    }

    /* Publish: set eid under lock so hit scans see the data atomically */
    pthread_mutex_lock(&ec->mu);
    s->layer      = layer;
    s->eid        = eid;
    s->gate_data  = g;
    s->up_data    = u;
    s->down_data  = d;
    s->slot_bytes = nb;
    s->heat       = 1;
    s->last_clock = ec->clock;
    s->pinned     = 1;
    s->loading    = 0;
    ec->misses++;
    ec->bytes_read += (uint64_t)nb;
    ev->gate_data = g; ev->up_data = u; ev->down_data = d; ev->_slot = s;
    pthread_mutex_unlock(&ec->mu);
    return 0;
}

/* ── Release lease ───────────────────────────────────────────────────── */
static void expert_release(ExpertCache *ec, ExpertView *ev) {
    if (!ev || !ev->_slot) {
        /* uncached copy: free */
        if (ev) { free(ev->gate_data); free(ev->up_data); free(ev->down_data); memset(ev, 0, sizeof *ev); }
        return;
    }
    pthread_mutex_lock(&ec->mu);
    ExpertSlot *s = (ExpertSlot *)ev->_slot;
    if (s->pinned > 0) s->pinned--;
    pthread_mutex_unlock(&ec->mu);
    memset(ev, 0, sizeof *ev);
}

/* ── Stats ───────────────────────────────────────────────────────────── */
typedef struct {
    uint64_t hits, misses, evictions, bytes_read;
    int      n_slots, n_resident;
    double   hit_rate;
} ExpertCacheStats;

static void expert_cache_stats(const ExpertCache *ec, ExpertCacheStats *st) {
    st->hits      = ec->hits;
    st->misses    = ec->misses;
    st->evictions = ec->evictions;
    st->bytes_read = ec->bytes_read;
    st->n_slots   = ec->n_slots;
    st->n_resident = 0;
    for (int i = 0; i < ec->n_slots; i++)
        if (ec->slots[i].eid >= 0) st->n_resident++;
    uint64_t total = ec->hits + ec->misses;
    st->hit_rate = total ? (double)ec->hits / (double)total : 0.0;
}

#endif /* PULSAR_EXPERT_H */
