/* model.h — Model configuration loaded from GGUF metadata.
 *
 * Supports:
 *   • llama (LLaMA-1/2/3, Mistral, Hermes, etc.)
 *   • qwen2 / qwen3 (dense and MoE variants)
 *   • deepseek (V2/V3/R1)
 *   • phi3 / phi4
 *
 * Configuration is read from GGUF key-value metadata following the ggml
 * specification: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#ifndef PULSAR_MODEL_H
#define PULSAR_MODEL_H

#include <stdint.h>
#include <string.h>
#include <math.h>
#include "gguf.h"

/* ── Architecture tag ────────────────────────────────────────────────── */
typedef enum {
    ARCH_UNKNOWN = 0,
    ARCH_LLAMA,       /* llama-1/2/3, mistral, gemma */
    ARCH_QWEN2,       /* Qwen2.x, Qwen3 dense */
    ARCH_QWEN3MOE,    /* Qwen3-30B-A3B, Qwen3-57B-A14B */
    ARCH_DEEPSEEK,    /* DeepSeek V2/V3/R1 (MoE) */
    ARCH_PHI3,        /* Phi-3 / Phi-4 */
    ARCH_OLMOE,       /* OLMoE */
    ARCH_MIXTRAL,     /* Mixtral (original) */
} ModelArch;

/* ── Rope scaling method ─────────────────────────────────────────────── */
typedef enum {
    ROPE_NONE = 0, ROPE_LINEAR, ROPE_YARN, ROPE_LONGROPE
} RopeType;

/* ── Full model configuration ────────────────────────────────────────── */
typedef struct {
    ModelArch arch;
    char arch_str[64];         /* "llama", "qwen2", ... */
    char model_name[256];

    /* Core dimensions */
    int32_t n_vocab;
    int32_t n_ctx;             /* max context length */
    int32_t n_embd;            /* hidden size */
    int32_t n_head;            /* query heads */
    int32_t n_head_kv;         /* key-value heads (GQA) */
    int32_t n_layer;
    int32_t n_ff;              /* feed-forward intermediate size */

    /* Attention */
    float   norm_eps;          /* RMSNorm / LayerNorm epsilon */
    float   norm_rms_eps;      /* RMSNorm epsilon (alias) */
    int32_t head_dim;          /* per-head dimension (n_embd / n_head, or override) */
    float   attn_logit_softcapping; /* 0 = disabled (Gemma 2 uses 50.0) */
    float   final_logit_softcapping;

    /* RoPE */
    float   rope_freq_base;
    float   rope_freq_scale;
    RopeType rope_type;
    float   rope_yarn_log_mul;
    int32_t rope_orig_ctx;
    float   rope_yarn_attn_factor;

    /* MoE parameters (zero = dense model) */
    int32_t n_expert;          /* total experts */
    int32_t n_expert_used;     /* active per token (top-k) */
    int32_t n_expert_shared;   /* shared experts (DeepSeek / Qwen3-MoE) */
    int32_t n_ff_exp;          /* expert intermediate size */
    int32_t n_ff_shexp;        /* shared expert intermediate size */
    int32_t first_dense_layer; /* first few layers may be dense */
    float   expert_weights_scale; /* routed expert scaling factor */

    /* Tokenizer */
    int32_t bos_token_id;
    int32_t eos_token_id;
    int32_t pad_token_id;
    char    chat_template[256];

    /* Quantization info (from tensor types in the GGUF) */
    ggml_type weight_type;     /* dominant quantization type */
    float     size_gb;         /* approximate size */
} ModelConfig;

/* ── Map arch string to enum ─────────────────────────────────────────── */
static ModelArch _arch_from_str(const char *s) {
    if (!s) return ARCH_UNKNOWN;
    if (!strncmp(s, "llama",    5) || !strcmp(s, "mistral") ||
        !strcmp(s, "gemma")       || !strcmp(s, "gemma2")   ||
        !strcmp(s, "falcon")      || !strcmp(s, "baichuan")) return ARCH_LLAMA;
    if (!strcmp(s, "qwen2"))      return ARCH_QWEN2;
    if (!strcmp(s, "qwen2_moe") || !strcmp(s, "qwen3_moe"))  return ARCH_QWEN3MOE;
    if (!strcmp(s, "deepseek2") || !strncmp(s, "deepseek", 8)) return ARCH_DEEPSEEK;
    if (!strncmp(s, "phi",  3))   return ARCH_PHI3;
    if (!strcmp(s, "olmoe"))      return ARCH_OLMOE;
    if (!strcmp(s, "mixtral"))    return ARCH_MIXTRAL;
    return ARCH_UNKNOWN;
}

/* ── Determine weight type from tensor scan ──────────────────────────── */
static ggml_type _dominant_type(const gguf_ctx *g) {
    int counts[GGML_TYPE_COUNT] = {0};
    for (int i = 0; i < g->n_tensors; i++) {
        int t = g->t[i].type;
        if (t >= 0 && t < GGML_TYPE_COUNT) counts[t]++;
    }
    /* ignore F32/F16/BF16 for small norm tensors */
    int best = GGML_Q4_K, best_n = 0;
    for (int t = GGML_Q4_0; t < GGML_TYPE_COUNT; t++) {
        if (counts[t] > best_n) { best_n = counts[t]; best = t; }
    }
    return (ggml_type)best;
}

/* ── Load ModelConfig from GGUF metadata ─────────────────────────────── */
static int model_config_load(const gguf_ctx *g, ModelConfig *cfg) {
    memset(cfg, 0, sizeof *cfg);

    /* Architecture */
    const char *arch_s = gguf_get_str(g, "general.architecture");
    if (!arch_s) arch_s = "";
    snprintf(cfg->arch_str, sizeof cfg->arch_str, "%s", arch_s);
    cfg->arch = _arch_from_str(arch_s);

    const char *name = gguf_get_str(g, "general.name");
    snprintf(cfg->model_name, sizeof cfg->model_name, "%s", name ? name : "unknown");

    /* Helper macro: read "arch.key" first, then "arch_fallback.key" */
#define GETINT(key, def)  gguf_get_int(g, (key), (def))
#define GETFLT(key, def)  (float)gguf_get_float(g, (key), (def))

    /* Dimensions — try arch-specific key then generic */
    char buf[128];
#define KK(k)  (snprintf(buf, sizeof buf, "%s.%s", arch_s, (k)), buf)

    cfg->n_vocab   = (int32_t)GETINT(KK("vocab_size"),        (int64_t)GETINT("tokenizer.ggml.tokens_count", 32000));
    cfg->n_ctx     = (int32_t)GETINT(KK("context_length"),    4096);
    cfg->n_embd    = (int32_t)GETINT(KK("embedding_length"),  4096);
    cfg->n_head    = (int32_t)GETINT(KK("attention.head_count"), 32);
    cfg->n_head_kv = (int32_t)GETINT(KK("attention.head_count_kv"), cfg->n_head);
    cfg->n_layer   = (int32_t)GETINT(KK("block_count"),       32);
    cfg->n_ff      = (int32_t)GETINT(KK("feed_forward_length"),
                                     (int64_t)(cfg->n_embd * 8 / 3));
    cfg->norm_rms_eps = GETFLT(KK("attention.layer_norm_rms_epsilon"), 1e-5f);
    cfg->norm_eps     = cfg->norm_rms_eps;

    /* head_dim */
    cfg->head_dim = (int32_t)GETINT(KK("attention.key_length"),
                                    cfg->n_head ? cfg->n_embd / cfg->n_head : 128);

    /* Softcapping */
    cfg->attn_logit_softcapping   = GETFLT(KK("attention.logit_softcapping"), 0.0f);
    cfg->final_logit_softcapping  = GETFLT(KK("logit_softcapping"), 0.0f);

    /* RoPE */
    cfg->rope_freq_base   = GETFLT(KK("rope.freq_base"), 10000.0f);
    cfg->rope_freq_scale  = GETFLT(KK("rope.scale_linear"), 1.0f);
    cfg->rope_orig_ctx    = (int32_t)GETINT(KK("rope.original_context_length"), cfg->n_ctx);
    const char *rope_type = gguf_get_str(g, KK("rope.scaling.type"));
    if (rope_type) {
        if (!strcmp(rope_type, "yarn"))     cfg->rope_type = ROPE_YARN;
        else if (!strcmp(rope_type, "linear")) cfg->rope_type = ROPE_LINEAR;
        else if (!strcmp(rope_type, "longrope")) cfg->rope_type = ROPE_LONGROPE;
    }
    cfg->rope_yarn_log_mul   = GETFLT(KK("rope.scaling.yarn_log_multiplier"), 0.1f);
    cfg->rope_yarn_attn_factor = GETFLT(KK("rope.scaling.attn_factor"), 1.0f);

    /* MoE */
    cfg->n_expert        = (int32_t)GETINT(KK("expert_count"),       0);
    cfg->n_expert_used   = (int32_t)GETINT(KK("expert_used_count"),  0);
    cfg->n_expert_shared = (int32_t)GETINT(KK("expert_shared_count"),0);
    cfg->n_ff_exp        = (int32_t)GETINT(KK("expert_feed_forward_length"),  cfg->n_ff);
    cfg->n_ff_shexp      = (int32_t)GETINT(KK("expert_shared_feed_forward_length"), cfg->n_ff);
    cfg->first_dense_layer = (int32_t)GETINT(KK("leading_dense_block_count"), 0);
    cfg->expert_weights_scale = GETFLT(KK("expert_weights_scale"), 1.0f);

    /* Tokenizer */
    cfg->bos_token_id = (int32_t)GETINT("tokenizer.ggml.bos_token_id", 1);
    cfg->eos_token_id = (int32_t)GETINT("tokenizer.ggml.eos_token_id", 2);
    cfg->pad_token_id = (int32_t)GETINT("tokenizer.ggml.padding_token_id", -1);
    const char *tmpl = gguf_get_str(g, "tokenizer.chat_template");
    if (tmpl) snprintf(cfg->chat_template, sizeof cfg->chat_template, "%.255s", tmpl);

    /* Weight type and approximate size */
    cfg->weight_type = _dominant_type(g);

    /* Sum up tensor bytes */
    int64_t total_bytes = 0;
    for (int i = 0; i < g->n_tensors; i++) total_bytes += g->t[i].nbytes;
    cfg->size_gb = (float)((double)total_bytes / 1e9);

#undef GETINT
#undef GETFLT
#undef KK

    return cfg->n_layer > 0 && cfg->n_embd > 0 ? 0 : -1;
}

/* ── Helpers ─────────────────────────────────────────────────────────── */
static int model_is_moe(const ModelConfig *cfg) {
    return cfg->n_expert > 0 && cfg->n_expert_used > 0;
}
static const char *model_arch_name(ModelArch a) {
    switch (a) {
    case ARCH_LLAMA:    return "llama";
    case ARCH_QWEN2:    return "qwen2";
    case ARCH_QWEN3MOE: return "qwen3-moe";
    case ARCH_DEEPSEEK: return "deepseek";
    case ARCH_PHI3:     return "phi";
    case ARCH_OLMOE:    return "olmoe";
    case ARCH_MIXTRAL:  return "mixtral";
    default:            return "unknown";
    }
}

#endif /* PULSAR_MODEL_H */
