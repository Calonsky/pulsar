/* pulsar.h — Shared types for Pulsar inference engine.
 *
 * Include this in every TU that needs SampleParams, GenerateParams,
 * PulsarCtx, or the generate callback type.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <stdint.h>

/* ── Sampling parameters ─────────────────────────────────────────────── */
typedef struct {
    float    temperature;
    float    top_p;
    int      top_k;
    float    min_p;
    float    rep_penalty;
    uint64_t seed;
} SampleParams;

/* ── Generation request (from HTTP or CLI) ───────────────────────────── */
typedef struct {
    char    prompt[65536];
    int     max_tokens;
    float   temperature;
    float   top_p;
    int     top_k;
    float   min_p;
    float   rep_penalty;
    uint64_t seed;
    int     stream;
} GenerateParams;

/* Forward declarations so callers don't need model.h / tok.h */
typedef struct PulsarModel PulsarModel;
typedef struct Tokenizer   Tokenizer;
typedef struct Rng         Rng;

/* ── Runtime context (owns model + tokenizer) ────────────────────────── */
typedef struct PulsarCtx {
    PulsarModel *model;
    Tokenizer   *tok;
    SampleParams sp;
    int          n_ctx;
} PulsarCtx;

/* ── Generate callback (called by serve.c) ───────────────────────────── */
typedef void (*GenerateFn)(PulsarCtx *ctx, const GenerateParams *p,
                           int fd, int stream, const char *model_id);
