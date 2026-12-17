/* sample.c — Token sampling for Pulsar.
 *
 * Implements temperature, top-k, top-p (nucleus), greedy, and min-p.
 * All samplers take a logits array and return a token id.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>

#include "../include/pulsar.h"

/* ── xoshiro256** PRNG ───────────────────────────────────────────────── */
struct Rng { uint64_t s[4]; };

static inline uint64_t rng_rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static uint64_t rng_next(Rng *r) {
    uint64_t res = rng_rotl(r->s[1] * 5, 7) * 9;
    uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0]; r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2]; r->s[0] ^= r->s[3];
    r->s[2] ^= t; r->s[3] = rng_rotl(r->s[3], 45);
    return res;
}
static void rng_seed(Rng *r, uint64_t seed) {
    r->s[0] = seed ^ 0x9e3779b97f4a7c15ULL;
    r->s[1] = r->s[0] + 0x6c62272e07bb0142ULL;
    r->s[2] = r->s[1] ^ (r->s[1] >> 30);
    r->s[3] = r->s[2] * 0xbf58476d1ce4e5b9ULL;
}
static float rng_float(Rng *r) {
    return (float)((rng_next(r) >> 11) * (1.0 / (1ULL << 53)));
}

/* ── Helpers ─────────────────────────────────────────────────────────── */
static void softmax_inplace(float *x, int n) {
    float m = x[0];
    for (int i = 1; i < n; i++) if (x[i] > m) m = x[i];
    float s = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - m); s += x[i]; }
    s = 1.0f / s;
    for (int i = 0; i < n; i++) x[i] *= s;
}

typedef struct { float val; int idx; } FloatIdx;
static int fi_cmp_desc(const void *a, const void *b) {
    return ((FloatIdx *)b)->val > ((FloatIdx *)a)->val ? 1 : -1;
}

/* ── Repetition penalty (in-place logit modification) ───────────────── */
void sample_apply_rep_penalty(float *logits, int n_vocab,
                              const int32_t *last_tokens, int n_last,
                              float penalty) {
    if (penalty == 1.0f || n_last == 0) return;
    for (int i = 0; i < n_last; i++) {
        int32_t id = last_tokens[i];
        if (id < 0 || id >= n_vocab) continue;
        if (logits[id] > 0) logits[id] /= penalty;
        else                logits[id] *= penalty;
    }
}

/* ── Greedy ──────────────────────────────────────────────────────────── */
int32_t sample_greedy(const float *logits, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (logits[i] > logits[best]) best = i;
    return (int32_t)best;
}

/* ── Sample with temperature + top-k + top-p + min-p ────────────────── */
int32_t sample_token(float *logits, int n_vocab, const SampleParams *sp, Rng *rng) {
    if (sp->temperature <= 0.0f) return sample_greedy(logits, n_vocab);

    /* Apply temperature */
    float inv_t = 1.0f / sp->temperature;
    for (int i = 0; i < n_vocab; i++) logits[i] *= inv_t;

    softmax_inplace(logits, n_vocab);

    /* Build sorted candidate list */
    FloatIdx *cands = (FloatIdx *)malloc((size_t)n_vocab * sizeof *cands);
    for (int i = 0; i < n_vocab; i++) { cands[i].val = logits[i]; cands[i].idx = i; }
    qsort(cands, (size_t)n_vocab, sizeof *cands, fi_cmp_desc);

    int keep = n_vocab;

    /* Top-k */
    if (sp->top_k > 0 && sp->top_k < keep) keep = sp->top_k;

    /* Min-p: drop tokens with prob < min_p * max_prob */
    if (sp->min_p > 0.0f && keep > 1) {
        float threshold = sp->min_p * cands[0].val;
        int nk = 1;
        while (nk < keep && cands[nk].val >= threshold) nk++;
        keep = nk;
    }

    /* Top-p (nucleus) */
    if (sp->top_p > 0.0f && sp->top_p < 1.0f) {
        float cum = 0.0f;
        int nk = 0;
        while (nk < keep) { cum += cands[nk].val; nk++; if (cum >= sp->top_p) break; }
        keep = nk;
    }

    /* Re-normalize over kept set */
    float s = 0.0f;
    for (int i = 0; i < keep; i++) s += cands[i].val;
    s = 1.0f / s;

    /* Sample */
    float r = rng_float(rng);
    float cum = 0.0f;
    int32_t chosen = cands[keep - 1].idx;
    for (int i = 0; i < keep; i++) {
        cum += cands[i].val * s;
        if (r <= cum) { chosen = cands[i].idx; break; }
    }

    free(cands);
    return chosen;
}

/* ── Convenience: build Rng from seed or time ────────────────────────── */
Rng *sample_rng_new(uint64_t seed) {
    Rng *r = (Rng *)malloc(sizeof *r);
    rng_seed(r, seed ? seed : (uint64_t)time(NULL));
    return r;
}
void sample_rng_free(Rng *r) { free(r); }
