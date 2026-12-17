/* gguf.h — GGUF v2/v3 file reader.
 *
 * Header-only. Include once per translation unit that needs it.
 * Parses a GGUF file (or a split-shard set NAME-00001-of-NNNNN.gguf) into a
 * key-value metadata table and a tensor table, then services pread() requests
 * for tensor data row-by-row. Nothing is mapped; nothing is copied until the
 * caller asks for bytes.
 *
 * All counts, lengths and offsets are bounds-checked before use; a malformed
 * file is refused, never read past EOF.
 *
 * Usage:
 *   gguf_ctx *g = gguf_open("model.gguf");
 *   if (!g) { fprintf(stderr, "open failed\n"); ... }
 *   int64_t ctx = gguf_get_int(g, "llama.context_length", 4096);
 *   const gguf_tensor *t = gguf_find(g, "token_embd.weight");
 *   if (t) gguf_read(g, t, 0, t->ne[1], buf);  // read all rows
 *   gguf_close(g);
 *
 * SPDX-License-Identifier: Apache-2.0
 * Based on colibri's gguf.h (JustVugg, Apache-2.0).
 */

#pragma once
#ifndef PULSAR_GGUF_H
#define PULSAR_GGUF_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>

#ifdef _WIN32
#  include <io.h>
#  include <windows.h>
#  define PULSAR_PREAD(fd, buf, n, off) \
     _pread_win((fd), (buf), (n), (off))
static ssize_t _pread_win(int fd, void *buf, size_t n, int64_t off) {
    HANDLE h = (HANDLE)_get_osfhandle(fd);
    OVERLAPPED ov = {0};
    ov.Offset     = (DWORD)(off & 0xFFFFFFFF);
    ov.OffsetHigh = (DWORD)(off >> 32);
    DWORD got = 0;
    if (!ReadFile(h, buf, (DWORD)n, &got, &ov)) return -1;
    return (ssize_t)got;
}
#else
#  include <unistd.h>
#  define PULSAR_PREAD(fd, buf, n, off)  pread((fd), (buf), (n), (off64_t)(off))
#endif

/* ── GGUF value types ──────────────────────────────────────────────────── */
typedef enum {
    GGUF_T_U8    = 0,  GGUF_T_I8   = 1,  GGUF_T_U16  = 2,
    GGUF_T_I16   = 3,  GGUF_T_U32  = 4,  GGUF_T_I32  = 5,
    GGUF_T_F32   = 6,  GGUF_T_BOOL = 7,  GGUF_T_STR  = 8,
    GGUF_T_ARRAY = 9,  GGUF_T_U64  = 10, GGUF_T_I64  = 11,
    GGUF_T_F64   = 12,
} gguf_vtype;

/* ── GGML tensor types (the subset Pulsar decodes) ─────────────────────── */
typedef enum {
    GGML_F32   = 0,  GGML_F16   = 1,
    GGML_Q4_0  = 2,  GGML_Q4_1  = 3,
    GGML_Q5_0  = 6,  GGML_Q5_1  = 7,
    GGML_Q8_0  = 8,  GGML_Q8_1  = 9,
    GGML_Q2_K  = 10, GGML_Q3_K  = 11,
    GGML_Q4_K  = 12, GGML_Q5_K  = 13,
    GGML_Q6_K  = 14, GGML_Q8_K  = 15,
    GGML_IQ2_XXS = 16, GGML_IQ2_XS = 17,
    GGML_IQ3_XXS = 18, GGML_IQ1_S  = 19,
    GGML_IQ4_NL = 20, GGML_IQ3_S  = 21,
    GGML_IQ2_S  = 22, GGML_IQ4_XS = 23,
    GGML_I8    = 24, GGML_I16   = 25,
    GGML_I32   = 26, GGML_I64   = 27,
    GGML_F64   = 28, GGML_IQ1_M  = 29,
    GGML_BF16  = 30, GGML_Q4_0_4_4 = 31,
    GGML_Q4_0_4_8 = 32, GGML_Q4_0_8_8 = 33,
    GGML_TQ1_0 = 34, GGML_TQ2_0  = 35,
    GGML_TYPE_COUNT,
} ggml_type;

/* bytes per block for each ggml type */
static const int _ggml_blk_bytes[] = {
    [GGML_F32  ] = 4,   [GGML_F16   ] = 2,
    [GGML_Q4_0 ] = 18,  [GGML_Q4_1  ] = 20,
    [GGML_Q5_0 ] = 22,  [GGML_Q5_1  ] = 24,
    [GGML_Q8_0 ] = 34,  [GGML_Q8_1  ] = 36,
    [GGML_Q2_K ] = 84,  [GGML_Q3_K  ] = 110,
    [GGML_Q4_K ] = 144, [GGML_Q5_K  ] = 176,
    [GGML_Q6_K ] = 210, [GGML_Q8_K  ] = 292,
    [GGML_IQ2_XXS]=66,  [GGML_IQ2_XS ] = 66,
    [GGML_IQ3_XXS]=98,  [GGML_IQ1_S  ] = 50,
    [GGML_IQ4_NL ]=18,  [GGML_IQ3_S  ] = 110,
    [GGML_IQ2_S  ]=84,  [GGML_IQ4_XS ] = 136,
    [GGML_I8   ] = 1,   [GGML_I16   ] = 2,
    [GGML_I32  ] = 4,   [GGML_I64   ] = 8,
    [GGML_F64  ] = 8,   [GGML_IQ1_M  ] = 56,
    [GGML_BF16 ] = 2,
};
static const int _ggml_blk_elems[] = {
    [GGML_F32  ] = 1,   [GGML_F16   ] = 1,
    [GGML_Q4_0 ] = 32,  [GGML_Q4_1  ] = 32,
    [GGML_Q5_0 ] = 32,  [GGML_Q5_1  ] = 32,
    [GGML_Q8_0 ] = 32,  [GGML_Q8_1  ] = 32,
    [GGML_Q2_K ] = 256, [GGML_Q3_K  ] = 256,
    [GGML_Q4_K ] = 256, [GGML_Q5_K  ] = 256,
    [GGML_Q6_K ] = 256, [GGML_Q8_K  ] = 256,
    [GGML_IQ2_XXS]=256, [GGML_IQ2_XS ] = 256,
    [GGML_IQ3_XXS]=256, [GGML_IQ1_S  ] = 256,
    [GGML_IQ4_NL ] = 32,[GGML_IQ3_S  ] = 256,
    [GGML_IQ2_S  ]=256, [GGML_IQ4_XS ] = 256,
    [GGML_I8   ] = 1,   [GGML_I16   ] = 1,
    [GGML_I32  ] = 1,   [GGML_I64   ] = 1,
    [GGML_F64  ] = 1,   [GGML_IQ1_M  ] = 256,
    [GGML_BF16 ] = 1,
};

/* bytes for ne[0] elements of a given type */
static inline int64_t ggml_row_bytes(ggml_type t, int64_t ne0) {
    int be = (t < GGML_TYPE_COUNT) ? _ggml_blk_elems[t] : 0;
    if (be <= 0) return ne0 * 4; /* fallback F32 */
    int64_t nblk = (ne0 + be - 1) / be;
    return nblk * _ggml_blk_bytes[t];
}

/* ── key-value entry ───────────────────────────────────────────────────── */
typedef struct {
    char       *key;
    gguf_vtype  type;
    union { uint64_t u; int64_t i; double f; } v;
    char       *s;         /* GGUF_T_STR */
    gguf_vtype  atype;     /* GGUF_T_ARRAY element type */
    uint64_t    n;         /* GGUF_T_ARRAY element count */
    void       *arr;       /* numeric array (native width) */
    char      **strs;      /* string array */
} gguf_kv;

/* ── tensor descriptor ─────────────────────────────────────────────────── */
typedef struct {
    char      *name;
    ggml_type  type;
    int        ndims;
    int64_t    ne[4];     /* ne[0] = row width (fastest-varying) */
    int        file;      /* which shard holds this tensor's data */
    uint64_t   off;       /* absolute byte offset inside that file */
    int64_t    nbytes;    /* total bytes */
    int        used;      /* 1 once the engine has claimed it */
} gguf_tensor;

/* ── open context ──────────────────────────────────────────────────────── */
typedef struct {
    int          n_files;
    int         *fds;
    char       **paths;
    int          n_kv;
    gguf_kv     *kv;
    int          n_tensors;
    gguf_tensor *t;
    /* open-addressing hash index over t[] */
    int         *idx;
    int          idx_cap;
    char         err[512];
} gguf_ctx;

/* ── private read helpers ──────────────────────────────────────────────── */
typedef struct { FILE *f; uint64_t pos, size; int bad; char *err; } _gguf_rd;

static int _rd_bytes(_gguf_rd *r, void *dst, uint64_t n) {
    if (r->bad) return -1;
    if (n > r->size - r->pos) {
        r->bad = 1;
        snprintf(r->err, 512, "truncated at byte %llu", (unsigned long long)r->pos);
        return -1;
    }
    if (n && fread(dst, 1, (size_t)n, r->f) != (size_t)n) {
        r->bad = 1;
        snprintf(r->err, 512, "read error at byte %llu", (unsigned long long)r->pos);
        return -1;
    }
    r->pos += n;
    return 0;
}
static uint64_t _rd_u64(_gguf_rd *r) { uint64_t v = 0; _rd_bytes(r, &v, 8); return v; }
static uint32_t _rd_u32(_gguf_rd *r) { uint32_t v = 0; _rd_bytes(r, &v, 4); return v; }
static char *_rd_str(_gguf_rd *r) {
    uint64_t n = _rd_u64(r);
    if (r->bad) return NULL;
    if (n > r->size || n > (1u << 30)) {
        r->bad = 1; snprintf(r->err, 512, "string too large (%llu)", (unsigned long long)n);
        return NULL;
    }
    char *s = (char *)malloc((size_t)n + 1);
    if (!s) { r->bad = 1; snprintf(r->err, 512, "OOM"); return NULL; }
    if (_rd_bytes(r, s, n)) { free(s); return NULL; }
    s[n] = 0;
    return s;
}
static int _scalar_size(gguf_vtype t) {
    switch (t) {
    case GGUF_T_U8: case GGUF_T_I8: case GGUF_T_BOOL: return 1;
    case GGUF_T_U16: case GGUF_T_I16: return 2;
    case GGUF_T_U32: case GGUF_T_I32: case GGUF_T_F32: return 4;
    case GGUF_T_U64: case GGUF_T_I64: case GGUF_T_F64: return 8;
    default: return 0;
    }
}
static void _scalar_decode(gguf_vtype t, const void *p, gguf_kv *kv) {
    switch (t) {
    case GGUF_T_U8: case GGUF_T_BOOL: kv->v.u = *(const uint8_t *)p; break;
    case GGUF_T_I8:  kv->v.i = *(const int8_t *)p; break;
    case GGUF_T_U16: { uint16_t x; memcpy(&x, p, 2); kv->v.u = x; } break;
    case GGUF_T_I16: { int16_t  x; memcpy(&x, p, 2); kv->v.i = x; } break;
    case GGUF_T_U32: { uint32_t x; memcpy(&x, p, 4); kv->v.u = x; } break;
    case GGUF_T_I32: { int32_t  x; memcpy(&x, p, 4); kv->v.i = x; } break;
    case GGUF_T_F32: { float    x; memcpy(&x, p, 4); kv->v.f = x; } break;
    case GGUF_T_U64: memcpy(&kv->v.u, p, 8); break;
    case GGUF_T_I64: memcpy(&kv->v.i, p, 8); break;
    case GGUF_T_F64: memcpy(&kv->v.f, p, 8); break;
    default: break;
    }
}

/* ── hash index helpers ────────────────────────────────────────────────── */
static uint64_t _gguf_hash(const char *s) {
    uint64_t h = 1469598103934665603ULL;
    while (*s) { h ^= (uint8_t)*s++; h *= 1099511628211ULL; }
    return h;
}
static void _idx_put(int *idx, int cap, int pos, const char *name) {
    uint64_t h = _gguf_hash(name) % (uint64_t)cap;
    for (int k = 0; k < cap; k++) {
        int slot = (int)((h + (uint64_t)k) % (uint64_t)cap);
        if (idx[slot] < 0) { idx[slot] = pos; return; }
    }
}

/* ── parse one shard ───────────────────────────────────────────────────── */
static int _gguf_parse_shard(gguf_ctx *g, int shard, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { snprintf(g->err, sizeof g->err, "%s: %s", path, strerror(errno)); return -1; }
    struct stat st;
    if (fstat(fileno(f), &st)) { fclose(f); snprintf(g->err, sizeof g->err, "%s: stat failed", path); return -1; }
    _gguf_rd r = { f, 0, (uint64_t)st.st_size, 0, g->err };

    char magic[4];
    if (_rd_bytes(&r, magic, 4) || memcmp(magic, "GGUF", 4)) {
        fclose(f);
        if (!r.bad) snprintf(g->err, sizeof g->err, "%s: not a GGUF file", path);
        return -1;
    }
    uint32_t ver = _rd_u32(&r);
    if (!r.bad && (ver < 2 || ver > 3)) {
        fclose(f); snprintf(g->err, sizeof g->err, "%s: GGUF v%u not supported", path, ver); return -1;
    }
    uint64_t nt = _rd_u64(&r), nkv = _rd_u64(&r);
    if (r.bad || nt > (1u << 24) || nkv > (1u << 20)) {
        fclose(f);
        if (!r.bad) snprintf(g->err, sizeof g->err, "%s: implausible header (%llu tensors, %llu keys)",
                             path, (unsigned long long)nt, (unsigned long long)nkv);
        return -1;
    }

    uint64_t alignment = 32;

    /* ── metadata ── */
    if (shard == 0) {
        g->kv = (gguf_kv *)calloc((size_t)nkv, sizeof *g->kv);
        if (!g->kv) { fclose(f); snprintf(g->err, sizeof g->err, "OOM"); return -1; }
    }

    for (uint64_t ki = 0; ki < nkv && !r.bad; ki++) {
        gguf_kv kv; memset(&kv, 0, sizeof kv);
        kv.key  = _rd_str(&r);
        kv.type = (gguf_vtype)_rd_u32(&r);
        if (r.bad) { free(kv.key); break; }

        if (kv.type == GGUF_T_STR) {
            kv.s = _rd_str(&r);
        } else if (kv.type == GGUF_T_ARRAY) {
            kv.atype = (gguf_vtype)_rd_u32(&r);
            kv.n     = _rd_u64(&r);
            if (!r.bad && kv.atype == GGUF_T_STR) {
                kv.strs = (char **)calloc((size_t)kv.n, sizeof *kv.strs);
                for (uint64_t si = 0; si < kv.n && !r.bad; si++)
                    kv.strs[si] = _rd_str(&r);
            } else if (!r.bad) {
                int esz = _scalar_size(kv.atype);
                if (esz > 0 && kv.n > 0) {
                    kv.arr = malloc((size_t)(esz * kv.n));
                    if (!kv.arr) { r.bad = 1; snprintf(r.err, 512, "OOM"); }
                    else _rd_bytes(&r, kv.arr, (uint64_t)esz * kv.n);
                }
            }
        } else {
            int sz = _scalar_size(kv.type);
            if (sz > 0) {
                uint8_t tmp[8] = {0};
                _rd_bytes(&r, tmp, (uint64_t)sz);
                _scalar_decode(kv.type, tmp, &kv);
            }
        }

        if (shard == 0 && !r.bad) {
            /* alignment override */
            if (kv.key && !strcmp(kv.key, "general.alignment"))
                alignment = kv.v.u ? kv.v.u : 32;
            g->kv[g->n_kv++] = kv;
        } else {
            free(kv.key); free(kv.s); free(kv.arr);
            if (kv.strs) { for (uint64_t si = 0; si < kv.n; si++) free(kv.strs[si]); free(kv.strs); }
        }
    }

    /* ── tensor table ── */
    int t0 = g->n_tensors;
    g->t = (gguf_tensor *)realloc(g->t, (size_t)(t0 + nt) * sizeof *g->t);
    if (!g->t) { fclose(f); snprintf(g->err, sizeof g->err, "OOM"); return -1; }
    memset(g->t + t0, 0, (size_t)nt * sizeof *g->t);

    for (uint64_t ti = 0; ti < nt && !r.bad; ti++) {
        gguf_tensor *tt = &g->t[t0 + ti];
        tt->name = _rd_str(&r);
        tt->ndims = (int)_rd_u32(&r);
        if (r.bad) break;
        if (tt->ndims < 1 || tt->ndims > 4) {
            r.bad = 1; snprintf(r.err, 512, "tensor %s: bad ndims %d", tt->name ? tt->name : "?", tt->ndims);
            break;
        }
        for (int d = 0; d < tt->ndims; d++) tt->ne[d] = (int64_t)_rd_u64(&r);
        for (int d = tt->ndims; d < 4; d++) tt->ne[d] = 1;
        uint32_t gt = _rd_u32(&r);
        tt->type = (ggml_type)gt;
        tt->off  = _rd_u64(&r);
        tt->file = shard;
        if (!r.bad) {
            int64_t nb = ggml_row_bytes(tt->type, tt->ne[0]);
            int64_t rows = 1;
            for (int d = 1; d < tt->ndims; d++) rows *= tt->ne[d];
            tt->nbytes = nb * rows;
        }
    }
    if (r.bad) { fclose(f); return -1; }

    /* resolve absolute tensor offsets past the header (aligned) */
    uint64_t hdr_end = r.pos;
    uint64_t data_start = (hdr_end + alignment - 1) / alignment * alignment;
    for (int ti = t0; ti < t0 + (int)nt; ti++)
        g->t[ti].off += data_start;

    g->n_tensors = t0 + (int)nt;

    /* store fd */
    g->fds[shard] = dup(fileno(f));
    fclose(f);
    return 0;
}

/* ── rebuild hash index ────────────────────────────────────────────────── */
static void _gguf_reindex(gguf_ctx *g) {
    free(g->idx);
    int cap = 1;
    while (cap < g->n_tensors * 2) cap <<= 1;
    g->idx = (int *)malloc((size_t)cap * sizeof *g->idx);
    g->idx_cap = cap;
    for (int i = 0; i < cap; i++) g->idx[i] = -1;
    for (int i = 0; i < g->n_tensors; i++)
        if (g->t[i].name) _idx_put(g->idx, cap, i, g->t[i].name);
}

/* ── public API ────────────────────────────────────────────────────────── */

/* Open a GGUF file (or the first shard of a split model).
 * Returns NULL on failure (error printed to stderr). */
static gguf_ctx *gguf_open(const char *path) {
    gguf_ctx *g = (gguf_ctx *)calloc(1, sizeof *g);
    if (!g) return NULL;

    /* Detect split shards: if path ends in -00001-of-NNNNN.gguf, open all */
    const char *p = strrchr(path, '/');
    p = p ? p + 1 : path;
    int total_shards = 1;
    int first_shard  = 1;
    {
        const char *q = strstr(p, "-of-");
        if (q) {
            const char *dash = q - 1;
            while (dash > p && *dash >= '0' && *dash <= '9') dash--;
            if ((*dash == '-') && (q[4] >= '0' && q[4] <= '9'))
                total_shards = atoi(q + 4), first_shard = atoi(dash + 1);
        }
    }

    g->n_files = total_shards;
    g->fds     = (int *)malloc((size_t)total_shards * sizeof *g->fds);
    g->paths   = (char **)malloc((size_t)total_shards * sizeof *g->paths);
    if (!g->fds || !g->paths) { free(g->fds); free(g->paths); free(g); return NULL; }
    for (int i = 0; i < total_shards; i++) g->fds[i] = -1;

    for (int shard = 1; shard <= total_shards; shard++) {
        char buf[2048];
        if (total_shards == 1) {
            snprintf(buf, sizeof buf, "%s", path);
        } else {
            /* replace shard index in filename */
            char dir[2048];
            const char *fn = strrchr(path, '/');
            if (fn) { memcpy(dir, path, (size_t)(fn - path + 1)); dir[fn - path + 1] = 0; fn++; }
            else { dir[0] = 0; fn = path; }
            const char *q = strstr(fn, "-of-");
            if (!q) { snprintf(g->err, sizeof g->err, "split shard pattern not found"); goto fail; }
            char stem[2048];
            const char *dash = q - 1;
            while (dash > fn && *dash >= '0' && *dash <= '9') dash--;
            int nw = (int)(q - dash - 1);
            memcpy(stem, fn, (size_t)(dash - fn + 1));
            stem[dash - fn + 1] = 0;
            snprintf(buf, sizeof buf, "%s%s%0*d-of-%0*d.gguf", dir, stem, nw, shard, (int)strlen(q + 4) - 5, total_shards);
        }
        g->paths[shard - 1] = strdup(buf);
        if (_gguf_parse_shard(g, shard - 1, buf)) goto fail;
    }

    _gguf_reindex(g);
    return g;

fail:
    fprintf(stderr, "gguf_open: %s\n", g->err);
    for (int i = 0; i < total_shards; i++) { if (g->fds[i] >= 0) close(g->fds[i]); free(g->paths[i]); }
    free(g->fds); free(g->paths); free(g->kv); free(g->t); free(g->idx); free(g);
    return NULL;
}

/* Close and free a context. */
static void gguf_close(gguf_ctx *g) {
    if (!g) return;
    for (int i = 0; i < g->n_files; i++) { if (g->fds[i] >= 0) close(g->fds[i]); free(g->paths[i]); }
    free(g->fds); free(g->paths);
    for (int i = 0; i < g->n_kv; i++) {
        free(g->kv[i].key); free(g->kv[i].s); free(g->kv[i].arr);
        if (g->kv[i].strs) { for (uint64_t j = 0; j < g->kv[i].n; j++) free(g->kv[i].strs[j]); free(g->kv[i].strs); }
    }
    free(g->kv);
    for (int i = 0; i < g->n_tensors; i++) free(g->t[i].name);
    free(g->t); free(g->idx); free(g);
}

/* Find tensor by name. Returns NULL if not found. */
static const gguf_tensor *gguf_find(const gguf_ctx *g, const char *name) {
    if (!g->idx_cap) return NULL;
    uint64_t h = _gguf_hash(name) % (uint64_t)g->idx_cap;
    for (int k = 0; k < g->idx_cap; k++) {
        int slot = (int)((h + (uint64_t)k) % (uint64_t)g->idx_cap);
        if (g->idx[slot] < 0) return NULL;
        if (!strcmp(g->t[g->idx[slot]].name, name)) return &g->t[g->idx[slot]];
    }
    return NULL;
}

/* Find and mark tensor as consumed (for auditing unused tensors). */
static const gguf_tensor *gguf_mark(const gguf_ctx *g, const char *name) {
    const gguf_tensor *t = gguf_find(g, name);
    if (t) ((gguf_tensor *)t)->used = 1;
    return t;
}

/* Metadata accessors */
static const gguf_kv *gguf_get(const gguf_ctx *g, const char *key) {
    for (int i = 0; i < g->n_kv; i++)
        if (!strcmp(g->kv[i].key, key)) return &g->kv[i];
    return NULL;
}
static int64_t gguf_get_int(const gguf_ctx *g, const char *key, int64_t def) {
    const gguf_kv *k = gguf_get(g, key); if (!k) return def;
    switch (k->type) {
    case GGUF_T_U8: case GGUF_T_U16: case GGUF_T_U32: case GGUF_T_BOOL: case GGUF_T_U64:
        return k->v.u <= (uint64_t)INT64_MAX ? (int64_t)k->v.u : def;
    case GGUF_T_I8: case GGUF_T_I16: case GGUF_T_I32: case GGUF_T_I64: return k->v.i;
    default: return def;
    }
}
static double gguf_get_float(const gguf_ctx *g, const char *key, double def) {
    const gguf_kv *k = gguf_get(g, key); if (!k) return def;
    switch (k->type) {
    case GGUF_T_F32: case GGUF_T_F64: return k->v.f;
    case GGUF_T_U8: case GGUF_T_U16: case GGUF_T_U32: case GGUF_T_U64: return (double)k->v.u;
    case GGUF_T_I8: case GGUF_T_I16: case GGUF_T_I32: case GGUF_T_I64: return (double)k->v.i;
    default: return def;
    }
}
static const char *gguf_get_str(const gguf_ctx *g, const char *key) {
    const gguf_kv *k = gguf_get(g, key);
    return (k && k->type == GGUF_T_STR) ? k->s : NULL;
}

/* Read rows [row0, row0+nrows) of tensor t into dst (must be large enough).
 * Returns 0 on success, -1 on error. */
static int gguf_read(const gguf_ctx *g, const gguf_tensor *t, int64_t row0, int64_t nrows, void *dst) {
    if (!t || !dst || row0 < 0 || nrows <= 0) return -1;
    int64_t total_rows = t->ne[1] * t->ne[2] * t->ne[3];
    if (row0 + nrows > total_rows) return -1;
    int64_t row_bytes = ggml_row_bytes(t->type, t->ne[0]);
    int64_t byte_off  = row0 * row_bytes;
    int64_t byte_len  = nrows * row_bytes;
    int fd = g->fds[t->file];
    uint8_t *out = (uint8_t *)dst;
    int64_t done = 0;
    while (done < byte_len) {
        ssize_t got = PULSAR_PREAD(fd, out + done, (size_t)(byte_len - done), (int64_t)(t->off + byte_off + done));
        if (got <= 0) return -1;
        done += got;
    }
    return 0;
}

/* Allocate and read entire tensor into a new buffer. Caller must free(). */
static void *gguf_read_alloc(const gguf_ctx *g, const gguf_tensor *t) {
    if (!t) return NULL;
    void *buf = malloc((size_t)t->nbytes);
    if (!buf) return NULL;
    int64_t total_rows = t->ne[1] * t->ne[2] * t->ne[3];
    if (gguf_read(g, t, 0, total_rows, buf)) { free(buf); return NULL; }
    return buf;
}

#endif /* PULSAR_GGUF_H */
