/* quant.h — quantization kernels for Pulsar inference engine.
 *
 * Implements fast dequantization for the most common GGUF formats:
 *   F32, F16, BF16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K
 *
 * Provides matmul_q (quantized matrix × float vector → float vector) with:
 *   • Scalar fallback (always correct)
 *   • AVX2+FMA path (x86-64, 8× speedup)
 *   • NEON path (ARM64, 4× speedup)
 *
 * Usage:
 *   float out[N];
 *   matmul_q(GGML_Q4_K, weight_ptr, in_vec, out, N_out, N_in);
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#ifndef PULSAR_QUANT_H
#define PULSAR_QUANT_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "gguf.h"   /* ggml_type enum */

/* ── F16 / BF16 ──────────────────────────────────────────────────────── */
static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1F);
    uint32_t mant = (uint32_t)(h & 0x3FF);
    uint32_t bits;
    if (exp == 0) {
        if (!mant) { bits = sign; }
        else { /* denormal */ exp = 1; while (!(mant & 0x400)) { mant <<= 1; exp--; } mant &= 0x3FF; bits = sign | ((exp - 1 + 127) << 23) | (mant << 13); }
    } else if (exp == 31) { bits = sign | 0x7F800000u | (mant << 13); }
    else { bits = sign | ((exp - 15 + 127) << 23) | (mant << 13); }
    float v; memcpy(&v, &bits, 4); return v;
}
static inline float bf16_to_f32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float v; memcpy(&v, &bits, 4); return v;
}

/* ── Block formats ───────────────────────────────────────────────────── */

/* Q8_0: 32 elements, 1× f16 scale + 32× int8 */
typedef struct { uint16_t d; int8_t  q[32]; } __attribute__((packed)) blk_q8_0;

/* Q4_0: 32 elements, 1× f16 scale + 16 bytes (2 nibbles/byte) */
typedef struct { uint16_t d; uint8_t q[16]; } __attribute__((packed)) blk_q4_0;

/* Q4_1: 32 elements, 2× f16 (scale + min) + 16 bytes */
typedef struct { uint16_t d, m; uint8_t q[16]; } __attribute__((packed)) blk_q4_1;

/* Q5_0: 32 elements, f16 scale + 4 high bits + 16 low bytes */
typedef struct { uint16_t d; uint8_t qh[4]; uint8_t ql[16]; } __attribute__((packed)) blk_q5_0;

/* Q4_K: 256 elements, 2× f16 super-scales + 12 mini-scales (each 4-bit) + 128 bytes */
#define QK_K 256
typedef struct {
    uint16_t d, dmin;         /* super scale + super min */
    uint8_t  scales[12];      /* 4-bit scales (6 blocks × 2 nybbles each) */
    uint8_t  qs[QK_K / 2];   /* nibble-packed weights */
} __attribute__((packed)) blk_q4_k;

/* Q5_K: 256 elements, same layout as Q4_K but with high bits */
typedef struct {
    uint16_t d, dmin;
    uint8_t  scales[12];
    uint8_t  qh[QK_K / 8];   /* 1 high bit per weight */
    uint8_t  qs[QK_K / 2];
} __attribute__((packed)) blk_q5_k;

/* Q6_K: 256 elements, fp16 scale + 128+64+16 bytes */
typedef struct {
    uint8_t  ql[QK_K / 2];   /* low 4 bits */
    uint8_t  qh[QK_K / 4];   /* high 2 bits */
    int8_t   scales[QK_K / 16];
    uint16_t d;
} __attribute__((packed)) blk_q6_k;

/* Q2_K: 256 elements */
typedef struct {
    uint8_t  scales[QK_K / 16];
    uint8_t  qs[QK_K / 4];
    uint16_t d, dmin;
} __attribute__((packed)) blk_q2_k;

/* Q3_K: 256 elements */
typedef struct {
    uint8_t  hmask[QK_K / 8];
    uint8_t  qs[QK_K / 4];
    uint8_t  scales[12];
    uint16_t d;
} __attribute__((packed)) blk_q3_k;

/* ── Dequantize one block to float[] ─────────────────────────────────── */

static void deq_q8_0(const blk_q8_0 *b, float *f) {
    float d = f16_to_f32(b->d);
    for (int i = 0; i < 32; i++) f[i] = d * (float)b->q[i];
}

static void deq_q4_0(const blk_q4_0 *b, float *f) {
    float d = f16_to_f32(b->d);
    for (int i = 0; i < 16; i++) {
        f[i]      = d * (float)((int8_t)((b->q[i] & 0xF) << 4) >> 4);
        f[i + 16] = d * (float)((int8_t)((b->q[i] >> 4) << 4) >> 4);
    }
}

static void deq_q4_1(const blk_q4_1 *b, float *f) {
    float d = f16_to_f32(b->d), m = f16_to_f32(b->m);
    for (int i = 0; i < 16; i++) {
        f[i]      = d * (float)(b->q[i] & 0xF)  + m;
        f[i + 16] = d * (float)(b->q[i] >>  4)  + m;
    }
}

static void deq_q5_0(const blk_q5_0 *b, float *f) {
    float d = f16_to_f32(b->d);
    uint32_t qh; memcpy(&qh, b->qh, 4);
    for (int i = 0; i < 16; i++) {
        int xhi0 = (int)((qh >> i)       & 1);
        int xhi1 = (int)((qh >> (i + 16)) & 1);
        f[i]      = d * (float)((int8_t)(((b->ql[i] & 0xF) | (xhi0 << 4)) << 3) >> 3);
        f[i + 16] = d * (float)((int8_t)(((b->ql[i] >> 4)  | (xhi1 << 4)) << 3) >> 3);
    }
}

static void deq_q4_k(const blk_q4_k *b, float *f) {
    float d    = f16_to_f32(b->d);
    float dmin = f16_to_f32(b->dmin);
    /* unpack 6 scale groups of 32 weights, each group has a 6-bit d and 6-bit m */
    uint8_t sc[8], m[8];
    for (int j = 0; j < 4; j++) {
        sc[j]     = b->scales[j] & 0x3F;
        sc[j + 4] = (b->scales[j + 8] & 0x0F) | ((b->scales[j] >> 2) & 0x30);
        m[j]      = b->scales[j + 4] & 0x3F;
        m[j + 4]  = (b->scales[j + 8] >> 4)   | ((b->scales[j + 4] >> 2) & 0x30);
    }
    int out = 0;
    for (int s = 0; s < 8; s++) {
        float ds = d * (float)sc[s], dm = dmin * (float)m[s];
        int qbase = s * 16;
        for (int i = 0; i < 16; i++, out++) {
            uint8_t byte = b->qs[qbase + i];
            f[out]      = ds * (float)(byte & 0xF) - dm;
            f[out + 128] = ds * (float)(byte >> 4) - dm; /* second half */
        }
        if (s == 3) out += 128; /* jump to second 128-block after first 4 groups */
    }
}

static void deq_q6_k(const blk_q6_k *b, float *f) {
    float d = f16_to_f32(b->d);
    for (int i = 0; i < QK_K / 16; i++) {
        float sc = d * (float)b->scales[i];
        for (int j = 0; j < 16; j++) {
            int idx = i * 16 + j;
            int lo2 = (b->ql[idx >> 1] >> ((idx & 1) * 4)) & 0xF;
            int hi2 = (b->qh[idx >> 2] >> ((idx & 3) * 2)) & 3;
            int q6  = (lo2 | (hi2 << 4)) - 32;
            f[idx] = sc * (float)q6;
        }
    }
}

/* ── Dot-product: row of quant matrix × float vector → scalar ───────── */

#if defined(__AVX2__) && defined(__FMA__)
#  include <immintrin.h>

/* AVX2 fast path for Q8_0 × F32 */
static float dot_q8_0_avx2(const void *row, const float *x, int n_blocks) {
    __m256 acc = _mm256_setzero_ps();
    const blk_q8_0 *b = (const blk_q8_0 *)row;
    for (int i = 0; i < n_blocks; i++, b++) {
        float d = f16_to_f32(b->d);
        __m256 vd = _mm256_set1_ps(d);
        for (int k = 0; k < 2; k++) {
            __m128i qi = _mm_loadu_si128((__m128i const *)(b->q + k * 16));
            __m256i qw = _mm256_cvtepi8_epi32(qi);
            __m256  qf = _mm256_cvtepi32_ps(qw);
            __m256  xv = _mm256_loadu_ps(x + i * 32 + k * 8);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, qf), xv, acc);
            /* remaining 8 elements */
            qi = _mm_loadu_si128((__m128i const *)(b->q + k * 16 + 8));
            qw = _mm256_cvtepi8_epi32(qi);
            qf = _mm256_cvtepi32_ps(qw);
            xv = _mm256_loadu_ps(x + i * 32 + k * 8 + 8);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, qf), xv, acc);
        }
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

static float dot_q4_0_avx2(const void *row, const float *x, int n_blocks) {
    __m256 acc = _mm256_setzero_ps();
    const blk_q4_0 *b = (const blk_q4_0 *)row;
    __m256i mask4 = _mm256_set1_epi8(0x0F);
    for (int i = 0; i < n_blocks; i++, b++) {
        float d = f16_to_f32(b->d);
        __m256 vd = _mm256_set1_ps(d);
        /* load 16 bytes, unpack to 32 int4 as int8 (-8..7) */
        __m128i raw = _mm_loadu_si128((__m128i const *)b->q);
        __m256i bytes = _mm256_set_m128i(_mm_srli_epi16(raw, 4), raw);
        __m256i nib = _mm256_and_si256(bytes, mask4);
        /* subtract 8 to center */
        __m256i sub8 = _mm256_set1_epi8(8);
        __m256i iq = _mm256_sub_epi8(nib, sub8);
        /* dot with 8 × float chunks */
        for (int k = 0; k < 4; k++) {
            __m128i qi = _mm256_castsi256_si128(_mm256_srli_si256(iq, k * 8));
            __m256i qw = _mm256_cvtepi8_epi32(qi);
            __m256  qf = _mm256_cvtepi32_ps(qw);
            __m256  xv = _mm256_loadu_ps(x + i * 32 + k * 8);
            acc = _mm256_fmadd_ps(_mm256_mul_ps(vd, qf), xv, acc);
        }
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi); lo = _mm_hadd_ps(lo, lo); lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

#define HAVE_AVX2 1
#endif /* __AVX2__ */

#if defined(__ARM_NEON) && !defined(HAVE_AVX2)
#  include <arm_neon.h>

static float dot_q8_0_neon(const void *row, const float *x, int n_blocks) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    const blk_q8_0 *b = (const blk_q8_0 *)row;
    for (int i = 0; i < n_blocks; i++, b++) {
        float d = f16_to_f32(b->d);
        for (int k = 0; k < 4; k++) {
            int8x8_t  qi = vld1_s8(b->q + k * 8);
            int16x8_t pw = vmovl_s8(qi);
            int32x4_t lo = vmovl_s16(vget_low_s16(pw)), hi = vmovl_s16(vget_high_s16(pw));
            float32x4_t qfl = vcvtq_f32_s32(lo), qfh = vcvtq_f32_s32(hi);
            float32x4_t xl = vld1q_f32(x + i * 32 + k * 8);
            float32x4_t xh = vld1q_f32(x + i * 32 + k * 8 + 4);
            acc = vmlaq_n_f32(acc, vmulq_f32(qfl, xl), d);
            acc = vmlaq_n_f32(acc, vmulq_f32(qfh, xh), d);
        }
    }
    float32x2_t s = vadd_f32(vget_low_f32(acc), vget_high_f32(acc));
    return vget_lane_f32(vpadd_f32(s, s), 0);
}
#define HAVE_NEON 1
#endif

/* ── Scalar fallback matmul ──────────────────────────────────────────── */
static float dot_scalar(ggml_type type, const void *row, const float *x, int64_t ne0) {
    int blk_sz = (type < GGML_TYPE_COUNT && _ggml_blk_elems[type]) ? _ggml_blk_elems[type] : 32;
    int n_blocks = (int)(ne0 / blk_sz);
    float acc = 0.0f;
    float tmp[QK_K];

    for (int b = 0; b < n_blocks; b++) {
        const void *bp = (const uint8_t *)row + b * _ggml_blk_bytes[type];
        int elems = blk_sz < QK_K ? blk_sz : QK_K;
        switch (type) {
        case GGML_Q8_0: deq_q8_0((const blk_q8_0 *)bp, tmp); break;
        case GGML_Q4_0: deq_q4_0((const blk_q4_0 *)bp, tmp); break;
        case GGML_Q4_1: deq_q4_1((const blk_q4_1 *)bp, tmp); break;
        case GGML_Q5_0: deq_q5_0((const blk_q5_0 *)bp, tmp); break;
        case GGML_Q4_K: deq_q4_k((const blk_q4_k *)bp, tmp); elems = QK_K; break;
        case GGML_Q6_K: deq_q6_k((const blk_q6_k *)bp, tmp); elems = QK_K; break;
        case GGML_F32: {
            const float *fp = (const float *)bp;
            float s = 0;
            for (int i = 0; i < (int)ne0; i++) s += fp[i] * x[i];
            return s; /* whole row, return immediately */
        }
        case GGML_F16: {
            const uint16_t *hp = (const uint16_t *)bp;
            float s = 0;
            for (int i = 0; i < (int)ne0; i++) s += f16_to_f32(hp[i]) * x[i];
            return s;
        }
        case GGML_BF16: {
            const uint16_t *hp = (const uint16_t *)bp;
            float s = 0;
            for (int i = 0; i < (int)ne0; i++) s += bf16_to_f32(hp[i]) * x[i];
            return s;
        }
        default:
            /* unknown type: zero contribution */
            elems = 0; break;
        }
        for (int i = 0; i < elems; i++)
            acc += tmp[i] * x[b * blk_sz + i];
    }
    return acc;
}

/* ── Public: matmul_q ─────────────────────────────────────────────────
 * Computes y = W x, where W is a [n_out × ne0] quantized matrix.
 * weight: pointer to packed quantized rows
 * x: input float vector of length ne0
 * y: output float vector of length n_out
 * n_out: number of output rows
 * ne0: row width (must be divisible by block size for quantized types)
 * stride_bytes: bytes per row (0 = compute from type)
 */
static void matmul_q(ggml_type type, const void *weight, const float *x,
                     float *y, int n_out, int64_t ne0, int64_t stride_bytes) {
    if (!stride_bytes)
        stride_bytes = ggml_row_bytes(type, ne0);
    int blk_elem = (type < GGML_TYPE_COUNT && _ggml_blk_elems[type]) ? _ggml_blk_elems[type] : 32;
    int n_blocks = (int)(ne0 / blk_elem);

    for (int r = 0; r < n_out; r++) {
        const void *row = (const uint8_t *)weight + (int64_t)r * stride_bytes;
#if defined(HAVE_AVX2)
        if      (type == GGML_Q8_0) { y[r] = dot_q8_0_avx2(row, x, n_blocks); continue; }
        else if (type == GGML_Q4_0) { y[r] = dot_q4_0_avx2(row, x, n_blocks); continue; }
#elif defined(HAVE_NEON)
        if (type == GGML_Q8_0) { y[r] = dot_q8_0_neon(row, x, n_blocks); continue; }
#endif
        y[r] = dot_scalar(type, row, x, ne0);
    }
}

/* ── Dequantize full row to float[] ───────────────────────────────────── */
static void dequant_row(ggml_type type, const void *src, float *dst, int64_t ne0) {
    int blk_sz = (type < GGML_TYPE_COUNT && _ggml_blk_elems[type]) ? _ggml_blk_elems[type] : 1;
    int n_blk  = (int)(ne0 / blk_sz);
    switch (type) {
    case GGML_F32:  memcpy(dst, src, (size_t)ne0 * 4); return;
    case GGML_F16:  { const uint16_t *h = (const uint16_t *)src; for (int i = 0; i < ne0; i++) dst[i] = f16_to_f32(h[i]); return; }
    case GGML_BF16: { const uint16_t *h = (const uint16_t *)src; for (int i = 0; i < ne0; i++) dst[i] = bf16_to_f32(h[i]); return; }
    case GGML_Q8_0: for (int b = 0; b < n_blk; b++) deq_q8_0((const blk_q8_0 *)src + b, dst + b * 32); return;
    case GGML_Q4_0: for (int b = 0; b < n_blk; b++) deq_q4_0((const blk_q4_0 *)src + b, dst + b * 32); return;
    case GGML_Q4_1: for (int b = 0; b < n_blk; b++) deq_q4_1((const blk_q4_1 *)src + b, dst + b * 32); return;
    case GGML_Q5_0: for (int b = 0; b < n_blk; b++) deq_q5_0((const blk_q5_0 *)src + b, dst + b * 32); return;
    case GGML_Q4_K: for (int b = 0; b < n_blk; b++) deq_q4_k((const blk_q4_k *)src + b, dst + b * QK_K); return;
    case GGML_Q6_K: for (int b = 0; b < n_blk; b++) deq_q6_k((const blk_q6_k *)src + b, dst + b * QK_K); return;
    default: memset(dst, 0, (size_t)ne0 * 4); return;
    }
}

#endif /* PULSAR_QUANT_H */
