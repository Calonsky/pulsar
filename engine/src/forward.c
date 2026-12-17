/* forward.c — Transformer forward pass for Pulsar.
 *
 * Implements the LLaMA/Qwen2/Qwen3-MoE forward pass, loading tensors from a
 * GGUF file and routing expert calls through ExpertCache for MoE models.
 *
 * Key design:
 *   - Dense (attention, shared experts, embeddings) → loaded once into RAM
 *   - Routed experts → streamed from disk via ExpertCache (LFRU)
 *   - All matmuls go through matmul_q() (AVX2/NEON/scalar)
 *   - OpenMP parallelism on the inner matmul loops
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <assert.h>
#ifdef _OPENMP
#  include <omp.h>
#endif

#include "../include/gguf.h"
#include "../include/quant.h"
#include "../include/model.h"
#include "../include/expert.h"

/* ── Tensor slab (all dense weights for one model) ───────────────────── */
typedef struct {
    void   *data;
    int64_t nbytes;
    ggml_type type;
    int64_t ne0, ne1;    /* [ne0] = row width, [ne1] = #rows */
} Slab;

static Slab slab_alloc(const gguf_ctx *g, const char *name) {
    Slab s = {0};
    const gguf_tensor *t = gguf_mark(g, name);
    if (!t) return s;
    s.data = gguf_read_alloc(g, t);
    s.nbytes = t->nbytes;
    s.type   = t->type;
    s.ne0    = t->ne[0];
    s.ne1    = t->ne[1] ? t->ne[1] : 1;
    return s;
}
static void slab_free(Slab *s) { free(s->data); memset(s, 0, sizeof *s); }

/* ── Layer weights ───────────────────────────────────────────────────── */
typedef struct {
    Slab attn_norm;      /* input layernorm */
    Slab ffn_norm;       /* post-attention layernorm */
    Slab q_proj, k_proj, v_proj, o_proj;   /* attention projections */
    Slab ffn_gate, ffn_up, ffn_down;       /* dense MLP */
    Slab ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp; /* shared experts (MoE) */
    Slab ffn_router;     /* MoE router gate */
} LayerWeights;

/* ── Full model ──────────────────────────────────────────────────────── */
typedef struct {
    ModelConfig     cfg;
    gguf_ctx       *g;
    Slab            embed;      /* token embeddings [vocab, n_embd] */
    Slab            norm;       /* final RMSNorm */
    Slab            lm_head;    /* output projection [vocab, n_embd] */
    LayerWeights   *layers;
    ExpertCache    *ec;
    /* KV cache */
    float          *kv_buf;     /* [n_layers, 2, kv_heads, n_ctx, head_dim] */
    int32_t         n_ctx_used;
} PulsarModel;

/* ── RMSNorm ─────────────────────────────────────────────────────────── */
static void rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = w[i] * (x[i] * ss);
}

/* ── Softmax ─────────────────────────────────────────────────────────── */
static void softmax(float *x, int n) {
    float m = x[0];
    for (int i = 1; i < n; i++) if (x[i] > m) m = x[i];
    float s = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - m); s += x[i]; }
    s = 1.0f / s;
    for (int i = 0; i < n; i++) x[i] *= s;
}

/* ── SiLU ────────────────────────────────────────────────────────────── */
static inline float silu(float x) { return x / (1.0f + expf(-x)); }

/* ── RoPE (single query/key vector) ──────────────────────────────────── */
static void rope_apply(float *x, int pos, int head_dim, float theta_base) {
    for (int i = 0; i < head_dim / 2; i++) {
        float theta = (float)pos / powf(theta_base, 2.0f * i / (float)head_dim);
        float c = cosf(theta), s = sinf(theta);
        float x0 = x[i], x1 = x[i + head_dim / 2];
        x[i]              = x0 * c - x1 * s;
        x[i + head_dim / 2] = x0 * s + x1 * c;
    }
}

/* ── Attention (single token decode, GQA) ────────────────────────────── */
static void attention_decode(
    PulsarModel *m, int layer, int pos,
    const float *x,            /* input  [n_embd] */
    float       *xout          /* output [n_embd] */
) {
    const ModelConfig *c = &m->cfg;
    int H = c->n_head, Hkv = c->n_head_kv, D = c->head_dim, E = c->n_embd;
    int groups = H / Hkv;
    LayerWeights *lw = &m->layers[layer];

    float *q = (float *)alloca((size_t)(H * D * sizeof(float)));
    float *k = (float *)alloca((size_t)(Hkv * D * sizeof(float)));
    float *v = (float *)alloca((size_t)(Hkv * D * sizeof(float)));

    /* Project Q, K, V */
    matmul_q(lw->q_proj.type, lw->q_proj.data, x, q, H * D, E, 0);
    matmul_q(lw->k_proj.type, lw->k_proj.data, x, k, Hkv * D, E, 0);
    matmul_q(lw->v_proj.type, lw->v_proj.data, x, v, Hkv * D, E, 0);

    /* Apply RoPE */
    for (int h = 0; h < H;   h++) rope_apply(q + h * D, pos, D, c->rope_freq_base);
    for (int h = 0; h < Hkv; h++) rope_apply(k + h * D, pos, D, c->rope_freq_base);

    /* Write to KV cache */
    int ctx_stride = c->n_head_kv * D;
    float *kc = m->kv_buf + ((int64_t)layer * 2 * c->n_head_kv * c->n_ctx * D);
    float *vc = kc + (int64_t)c->n_head_kv * c->n_ctx * D;
    memcpy(kc + (int64_t)pos * ctx_stride, k, (size_t)(Hkv * D * sizeof(float)));
    memcpy(vc + (int64_t)pos * ctx_stride, v, (size_t)(Hkv * D * sizeof(float)));

    /* Scaled dot-product attention */
    float scale = 1.0f / sqrtf((float)D);
    float *attn_out = (float *)alloca((size_t)(H * D * sizeof(float)));
    float *scores   = (float *)alloca((size_t)((pos + 1) * sizeof(float)));

    for (int h = 0; h < H; h++) {
        int hkv = h / groups;
        const float *qh  = q + h * D;
        const float *kch = kc + (int64_t)hkv * c->n_ctx * D;
        const float *vch = vc + (int64_t)hkv * c->n_ctx * D;

        for (int t = 0; t <= pos; t++) {
            float dot = 0.0f;
            const float *kt = kch + (int64_t)t * D;
            for (int d = 0; d < D; d++) dot += qh[d] * kt[d];
            scores[t] = dot * scale;
        }
        softmax(scores, pos + 1);

        float *out_h = attn_out + h * D;
        memset(out_h, 0, (size_t)(D * sizeof(float)));
        for (int t = 0; t <= pos; t++) {
            const float *vt = vch + (int64_t)t * D;
            float a = scores[t];
            for (int d = 0; d < D; d++) out_h[d] += a * vt[d];
        }
    }

    /* Output projection */
    matmul_q(lw->o_proj.type, lw->o_proj.data, attn_out, xout, E, H * D, 0);
}

/* ── Dense MLP (SwiGLU) ──────────────────────────────────────────────── */
static void dense_mlp(const Slab *gate, const Slab *up, const Slab *down,
                      const float *x, float *out, int n_ff, int n_embd) {
    float *gv = (float *)alloca((size_t)(n_ff * sizeof(float)));
    float *uv = (float *)alloca((size_t)(n_ff * sizeof(float)));
    matmul_q(gate->type, gate->data, x, gv, n_ff, n_embd, 0);
    matmul_q(up->type,   up->data,   x, uv, n_ff, n_embd, 0);
    for (int i = 0; i < n_ff; i++) gv[i] = silu(gv[i]) * uv[i];
    matmul_q(down->type, down->data, gv, out, n_embd, n_ff, 0);
}

/* ── MoE layer ───────────────────────────────────────────────────────── */
static void moe_layer(PulsarModel *m, int layer,
                      const float *x, float *out, int n_embd) {
    const ModelConfig *c = &m->cfg;
    LayerWeights *lw = &m->layers[layer];
    int ne = c->n_expert, nused = c->n_expert_used;

    /* Router */
    float *logits = (float *)alloca((size_t)(ne * sizeof(float)));
    matmul_q(lw->ffn_router.type, lw->ffn_router.data, x, logits, ne, n_embd, 0);

    /* Top-K routing */
    int *topk_idx = (int *)alloca((size_t)(nused * sizeof(int)));
    float *topk_w = (float *)alloca((size_t)(nused * sizeof(float)));

    /* Sigmoid weights (like DeepSeek/Qwen3-MoE) */
    for (int i = 0; i < ne; i++) logits[i] = 1.0f / (1.0f + expf(-logits[i]));

    /* Simple top-k selection */
    for (int k = 0; k < nused; k++) {
        int best = 0;
        for (int i = 1; i < ne; i++) {
            /* skip already selected */
            int skip = 0;
            for (int j = 0; j < k; j++) if (topk_idx[j] == i) { skip = 1; break; }
            if (!skip && logits[i] > logits[best]) best = i;
        }
        topk_idx[k] = best;
        topk_w[k]   = logits[best];
    }
    /* Normalize weights */
    float wsum = 0.0f;
    for (int k = 0; k < nused; k++) wsum += topk_w[k];
    if (wsum > 1e-6f) for (int k = 0; k < nused; k++) topk_w[k] /= wsum;
    /* Apply expert scaling */
    if (c->expert_weights_scale != 0.0f && c->expert_weights_scale != 1.0f)
        for (int k = 0; k < nused; k++) topk_w[k] *= c->expert_weights_scale;

    memset(out, 0, (size_t)(n_embd * sizeof(float)));
    float *exp_out = (float *)alloca((size_t)(n_embd * sizeof(float)));
    float *gv = (float *)alloca((size_t)(c->n_ff_exp * sizeof(float)));
    float *uv = (float *)alloca((size_t)(c->n_ff_exp * sizeof(float)));

    for (int k = 0; k < nused; k++) {
        int eid = topk_idx[k];
        ExpertView ev;
        if (expert_lookup(m->ec, layer, eid, &ev)) continue;

        matmul_q(m->cfg.weight_type, ev.gate_data, x, gv, c->n_ff_exp, n_embd, 0);
        matmul_q(m->cfg.weight_type, ev.up_data,   x, uv, c->n_ff_exp, n_embd, 0);
        for (int i = 0; i < c->n_ff_exp; i++) gv[i] = silu(gv[i]) * uv[i];
        matmul_q(m->cfg.weight_type, ev.down_data, gv, exp_out, n_embd, c->n_ff_exp, 0);

        float w = topk_w[k];
        for (int i = 0; i < n_embd; i++) out[i] += w * exp_out[i];
        expert_release(m->ec, &ev);
    }

    /* Add shared experts */
    if (c->n_expert_shared > 0 && lw->ffn_gate_shexp.data) {
        dense_mlp(&lw->ffn_gate_shexp, &lw->ffn_up_shexp, &lw->ffn_down_shexp,
                  x, exp_out, c->n_ff_shexp, n_embd);
        for (int i = 0; i < n_embd; i++) out[i] += exp_out[i];
    }
}

/* ── Single-token forward pass ───────────────────────────────────────── */
int forward_token(PulsarModel *m, int32_t token, int pos, float *logits_out) {
    const ModelConfig *c = &m->cfg;
    int E = c->n_embd;

    /* Embed */
    float *x = (float *)alloca((size_t)(E * sizeof(float)));
    if (!m->embed.data) return -1;
    int64_t row_bytes = ggml_row_bytes(m->embed.type, m->embed.ne0);
    const void *row = (const uint8_t *)m->embed.data + (int64_t)token * row_bytes;
    dequant_row(m->embed.type, row, x, E);

    float *x2 = (float *)alloca((size_t)(E * sizeof(float)));

    for (int layer = 0; layer < c->n_layer; layer++) {
        LayerWeights *lw = &m->layers[layer];

        /* Attention norm + attention + residual */
        float *norm_buf = (float *)alloca((size_t)(E * sizeof(float)));
        float *attn_buf = (float *)alloca((size_t)(E * sizeof(float)));
        {
            float *w = (float *)alloca((size_t)(E * sizeof(float)));
            dequant_row(lw->attn_norm.type, lw->attn_norm.data, w, E);
            rmsnorm(norm_buf, x, w, E, c->norm_rms_eps);
        }
        attention_decode(m, layer, pos, norm_buf, attn_buf);
        for (int i = 0; i < E; i++) x[i] += attn_buf[i];

        /* FFN norm */
        {
            float *w = (float *)alloca((size_t)(E * sizeof(float)));
            dequant_row(lw->ffn_norm.type, lw->ffn_norm.data, w, E);
            rmsnorm(norm_buf, x, w, E, c->norm_rms_eps);
        }

        /* FFN */
        if (model_is_moe(c) && layer >= c->first_dense_layer && lw->ffn_router.data) {
            moe_layer(m, layer, norm_buf, x2, E);
        } else if (lw->ffn_gate.data) {
            dense_mlp(&lw->ffn_gate, &lw->ffn_up, &lw->ffn_down,
                      norm_buf, x2, c->n_ff, E);
        } else {
            memset(x2, 0, (size_t)(E * sizeof(float)));
        }
        for (int i = 0; i < E; i++) x[i] += x2[i];
    }

    /* Final norm */
    if (m->norm.data) {
        float *w = (float *)alloca((size_t)(E * sizeof(float)));
        dequant_row(m->norm.type, m->norm.data, w, E);
        rmsnorm(x, x, w, E, c->norm_rms_eps);
    }

    /* LM head → logits */
    if (!m->lm_head.data || !logits_out) return 0;
    matmul_q(m->lm_head.type, m->lm_head.data, x, logits_out, c->n_vocab, E, 0);
    return 0;
}

/* ── Load model from GGUF ────────────────────────────────────────────── */
ModelConfig *_pulsar_cfg(PulsarModel *m) { return &m->cfg; }

PulsarModel *pulsar_load(const char *path, size_t expert_cache_mb) {
    gguf_ctx *g = gguf_open(path);
    if (!g) return NULL;

    PulsarModel *m = (PulsarModel *)calloc(1, sizeof *m);
    if (!m) { gguf_close(g); return NULL; }
    m->g = g;

    const ModelConfig *c = &m->cfg;  /* points into m->cfg; valid even before config loads */

    if (model_config_load(g, &m->cfg)) {
        fprintf(stderr, "pulsar_load: failed to parse model config\n");
        goto fail;
    }
    fprintf(stderr, "  arch=%s  layers=%d  heads=%d/%d  embd=%d",
            c->arch_str, c->n_layer, c->n_head, c->n_head_kv, c->n_embd);
    if (model_is_moe(c))
        fprintf(stderr, "  experts=%d/%d", c->n_expert_used, c->n_expert);
    fprintf(stderr, "  size=%.1f GB\n", c->size_gb);

    /* Load embeddings and norms */
    m->embed = slab_alloc(g, "token_embd.weight");
    m->norm  = slab_alloc(g, "output_norm.weight");
    m->lm_head = slab_alloc(g, "output.weight");
    if (!m->lm_head.data) m->lm_head = m->embed; /* tied embeddings */

    /* Layer weights */
    m->layers = (LayerWeights *)calloc((size_t)c->n_layer, sizeof *m->layers);
    if (!m->layers) goto fail;

    for (int l = 0; l < c->n_layer; l++) {
        LayerWeights *lw = &m->layers[l];
        char name[128];
#define LN(pat) (snprintf(name, sizeof name, pat, l), name)
        lw->attn_norm = slab_alloc(g, LN("blk.%d.attn_norm.weight"));
        lw->ffn_norm  = slab_alloc(g, LN("blk.%d.ffn_norm.weight"));
        lw->q_proj    = slab_alloc(g, LN("blk.%d.attn_q.weight"));
        lw->k_proj    = slab_alloc(g, LN("blk.%d.attn_k.weight"));
        lw->v_proj    = slab_alloc(g, LN("blk.%d.attn_v.weight"));
        lw->o_proj    = slab_alloc(g, LN("blk.%d.attn_output.weight"));

        if (model_is_moe(c) && l >= c->first_dense_layer) {
            lw->ffn_router = slab_alloc(g, LN("blk.%d.ffn_gate_inp.weight"));
            /* shared experts */
            lw->ffn_gate_shexp = slab_alloc(g, LN("blk.%d.ffn_gate_shexp.weight"));
            lw->ffn_up_shexp   = slab_alloc(g, LN("blk.%d.ffn_up_shexp.weight"));
            lw->ffn_down_shexp = slab_alloc(g, LN("blk.%d.ffn_down_shexp.weight"));
        } else {
            lw->ffn_gate = slab_alloc(g, LN("blk.%d.ffn_gate.weight"));
            lw->ffn_up   = slab_alloc(g, LN("blk.%d.ffn_up.weight"));
            lw->ffn_down = slab_alloc(g, LN("blk.%d.ffn_down.weight"));
        }
#undef LN
    }

    /* Expert cache */
    if (model_is_moe(c)) {
        ExpertCacheConfig ecc = {
            .g           = g,
            .shape       = { .hidden = c->n_embd, .inter = c->n_ff_exp, .type = c->weight_type },
            .n_layers    = c->n_layer,
            .n_experts   = c->n_expert,
            .ram_bytes   = expert_cache_mb * 1024ULL * 1024ULL,
        };
        m->ec = expert_cache_create(&ecc);
        if (!m->ec) { fprintf(stderr, "failed to create expert cache\n"); goto fail; }
    }

    /* KV cache */
    int64_t kv_bytes = (int64_t)c->n_layer * 2 * c->n_head_kv * c->n_ctx * c->head_dim * sizeof(float);
    m->kv_buf = (float *)calloc(1, (size_t)kv_bytes);
    if (!m->kv_buf) goto fail;

    return m;

fail:
    if (m->layers) { for (int l = 0; l < c->n_layer; l++) {
        LayerWeights *lw = &m->layers[l];
        slab_free(&lw->attn_norm); slab_free(&lw->ffn_norm);
        slab_free(&lw->q_proj); slab_free(&lw->k_proj); slab_free(&lw->v_proj); slab_free(&lw->o_proj);
        slab_free(&lw->ffn_gate); slab_free(&lw->ffn_up); slab_free(&lw->ffn_down);
        slab_free(&lw->ffn_gate_shexp); slab_free(&lw->ffn_up_shexp); slab_free(&lw->ffn_down_shexp);
        slab_free(&lw->ffn_router);
    } free(m->layers); }
    slab_free(&m->embed); slab_free(&m->norm); slab_free(&m->lm_head);
    expert_cache_destroy(m->ec);
    free(m->kv_buf);
    gguf_close(g);
    free(m);
    return NULL;
}

void pulsar_free(PulsarModel *m) {
    if (!m) return;
    if (m->layers) {
        for (int l = 0; l < m->cfg.n_layer; l++) {
            LayerWeights *lw = &m->layers[l];
            slab_free(&lw->attn_norm); slab_free(&lw->ffn_norm);
            slab_free(&lw->q_proj); slab_free(&lw->k_proj); slab_free(&lw->v_proj); slab_free(&lw->o_proj);
            slab_free(&lw->ffn_gate); slab_free(&lw->ffn_up); slab_free(&lw->ffn_down);
            slab_free(&lw->ffn_gate_shexp); slab_free(&lw->ffn_up_shexp); slab_free(&lw->ffn_down_shexp);
            slab_free(&lw->ffn_router);
        }
        free(m->layers);
    }
    slab_free(&m->embed); slab_free(&m->norm);
    if (m->lm_head.data != m->embed.data) slab_free(&m->lm_head);
    expert_cache_destroy(m->ec);
    free(m->kv_buf);
    gguf_close(m->g);
    free(m);
}
