/* tok.c — BPE tokenizer for Pulsar.
 *
 * Reads tokenizer.json (HuggingFace format). Supports BPE merge rules,
 * added_tokens, special tokens, and byte-level fallback. Compatible with
 * Llama3 (cl100k), Qwen3, Mistral, and GPT-2 vocabularies.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <ctype.h>
#include <assert.h>

/* ── Minimal JSON parser (no deps) ──────────────────────────────────── */
typedef struct { const char *p; size_t len; } Span;

static void js_skip_ws(const char **p) {
    while (**p && (unsigned char)**p <= 32) (*p)++;
}
static int js_peek(const char **p) { js_skip_ws(p); return **p; }

/* Returns 1 if at start of a JSON string, advances past the closing " */
static int js_string(const char **p, char *out, size_t cap) {
    js_skip_ws(p);
    if (**p != '"') return 0;
    (*p)++;
    size_t n = 0;
    while (**p && **p != '"') {
        if (**p == '\\') {
            (*p)++;
            switch (**p) {
                case '"': case '\\': case '/': if (n < cap-1) out[n++] = **p; break;
                case 'n': if (n < cap-1) out[n++] = '\n'; break;
                case 'r': if (n < cap-1) out[n++] = '\r'; break;
                case 't': if (n < cap-1) out[n++] = '\t'; break;
                case 'b': if (n < cap-1) out[n++] = '\b'; break;
                case 'f': if (n < cap-1) out[n++] = '\f'; break;
                case 'u': {
                    /* decode \uXXXX as UTF-8 */
                    char hex[5] = {0};
                    for (int k = 0; k < 4 && *((*p)+1+k); k++) hex[k] = *((*p)+1+k);
                    (*p) += 4;
                    unsigned int cp = (unsigned int)strtol(hex, NULL, 16);
                    if (cp < 0x80) {
                        if (n < cap-1) out[n++] = (char)cp;
                    } else if (cp < 0x800) {
                        if (n+1 < cap-1) { out[n++] = (char)(0xC0|(cp>>6)); out[n++] = (char)(0x80|(cp&0x3F)); }
                    } else {
                        if (n+2 < cap-1) { out[n++] = (char)(0xE0|(cp>>12)); out[n++] = (char)(0x80|((cp>>6)&0x3F)); out[n++] = (char)(0x80|(cp&0x3F)); }
                    }
                    break;
                }
                default: if (n < cap-1) out[n++] = **p; break;
            }
        } else {
            if (n < cap-1) out[n++] = **p;
        }
        (*p)++;
    }
    if (**p == '"') (*p)++;
    out[n] = '\0';
    return 1;
}

static int64_t js_int(const char **p) {
    js_skip_ws(p);
    char *end;
    int64_t v = strtoll(*p, &end, 10);
    *p = end;
    return v;
}

static void js_skip_value(const char **p) {
    js_skip_ws(p);
    int c = **p;
    if (c == '"') { char buf[4096]; js_string(p, buf, sizeof buf); return; }
    if (c == '{' || c == '[') {
        int depth = 0, end = (c == '{') ? '}' : ']';
        do {
            c = *(*p)++;
            if (c == '{' || c == '[') depth++;
            else if (c == '}' || c == ']') depth--;
            else if (c == '"') {
                (*p)--;  /* back up to re-parse string to skip escaped chars */
                char buf[4096]; js_string(p, buf, sizeof buf);
            }
        } while (c && depth > 0);
        return;
    }
    while (**p && **p != ',' && **p != '}' && **p != ']') (*p)++;
}

/* ── Token entry ─────────────────────────────────────────────────────── */
#define TOK_MAX_STR 256

typedef struct {
    char    str[TOK_MAX_STR];  /* UTF-8 piece (decoded from Ġ / Ċ encoding) */
    int32_t id;
    int     special;
} TokEntry;

typedef struct {
    int32_t l, r;
    int32_t rank;
} BpeMerge;

/* ── Hash entry ──────────────────────────────────────────────────────── */
typedef struct { const char *key; int32_t id; } TokHEntry;

/* ── Tokenizer struct ────────────────────────────────────────────────── */
typedef struct Tokenizer {
    TokEntry  *vocab;       /* indexed by token id */
    int32_t    vocab_size;
    BpeMerge  *merges;
    int32_t    n_merges;

    /* Special token IDs */
    int32_t    bos_id, eos_id, unk_id, pad_id;

    /* Reverse lookup: string → id via open-addressing hash */
    TokHEntry *ht;
    int32_t    ht_cap;

    /* Byte tokens for byte-level fallback */
    int32_t    byte_tok[256];
} Tokenizer;

/* ── Hash helpers ────────────────────────────────────────────────────── */
static uint64_t fnv1a(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    while (*s) { h ^= (uint8_t)*s++; h *= 1099511628211ULL; }
    return h;
}

static void ht_insert(Tokenizer *t, const char *key, int32_t id) {
    uint64_t h = fnv1a(key) & (uint64_t)(t->ht_cap - 1);
    while (t->ht[h].key) h = (h + 1) & (uint64_t)(t->ht_cap - 1);
    t->ht[h].key = key;
    t->ht[h].id  = id;
}

static int32_t ht_lookup(const Tokenizer *t, const char *key) {
    uint64_t h = fnv1a(key) & (uint64_t)(t->ht_cap - 1);
    while (t->ht[h].key) {
        if (strcmp(t->ht[h].key, key) == 0) return t->ht[h].id;
        h = (h + 1) & (uint64_t)(t->ht_cap - 1);
    }
    return -1;
}

/* ── GPT-2 / Llama3 byte-level decoding (Ġ→space, Ċ→newline, etc.) ── */
static const char *gpt2_byte_decode(const char *s, char *out, size_t cap) {
    /* HuggingFace BPE stores space as Ġ (U+0120) and newline as Ċ (U+010A).
     * We decode those back to ASCII. */
    size_t n = 0;
    const uint8_t *u = (const uint8_t *)s;
    while (*u && n < cap - 1) {
        if (u[0] == 0xC4 && u[1] == 0xA0) { out[n++] = ' '; u += 2; }
        else if (u[0] == 0xC4 && u[1] == 0x8A) { out[n++] = '\n'; u += 2; }
        else if (u[0] == 0xC4 && u[1] == 0x87) { out[n++] = '\t'; u += 2; }  /* č→\t */
        else if (u[0] == 0xC3 && u[1] >= 0x80 && u[1] <= 0xBF) {
            /* Latin supplement block → byte literal; convert unicode codepoint back to byte */
            uint32_t cp = ((uint32_t)(u[0] & 0x1F) << 6) | (u[1] & 0x3F);
            if (cp >= 0xA1 && cp <= 0xFF) { out[n++] = (char)(cp - 0xA1 + 0x21); u += 2; }
            else { out[n++] = *u++; }
        } else { out[n++] = *u++; }
    }
    out[n] = '\0';
    return out;
}

/* ── Load tokenizer.json ─────────────────────────────────────────────── */
Tokenizer *tok_load(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "tok_load: cannot open %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END); long flen = ftell(f); rewind(f);
    char *buf = (char *)malloc((size_t)flen + 1);
    if (!buf) { fclose(f); return NULL; }
    fread(buf, 1, (size_t)flen, f);
    buf[flen] = '\0';
    fclose(f);

    Tokenizer *t = (Tokenizer *)calloc(1, sizeof *t);
    if (!t) { free(buf); return NULL; }
    t->bos_id = t->eos_id = t->unk_id = t->pad_id = -1;
    for (int i = 0; i < 256; i++) t->byte_tok[i] = -1;

    const char *p = buf;

    /* We expect: { "model": { "type": "BPE", "vocab": {...}, "merges": [...] }, ... } */
    /* Walk the top-level object */
    if (js_peek(&p) != '{') goto fail;
    p++;  /* skip { */

    while (js_peek(&p) != '}' && *p) {
        char key[128];
        if (!js_string(&p, key, sizeof key)) goto fail;
        js_skip_ws(&p); if (*p == ':') p++;

        if (strcmp(key, "model") == 0) {
            /* nested object: type, vocab, merges */
            if (js_peek(&p) != '{') { js_skip_value(&p); goto next_top; }
            p++;
            while (js_peek(&p) != '}' && *p) {
                char mkey[64];
                if (!js_string(&p, mkey, sizeof mkey)) break;
                js_skip_ws(&p); if (*p == ':') p++;

                if (strcmp(mkey, "vocab") == 0) {
                    /* { "token_str": id, ... } */
                    if (js_peek(&p) != '{') { js_skip_value(&p); goto next_model; }
                    p++;
                    /* First pass: count entries */
                    const char *pp = p;
                    int32_t cnt = 0;
                    while (js_peek(&pp) != '}' && *pp) {
                        char vk[TOK_MAX_STR]; js_string(&pp, vk, sizeof vk);
                        js_skip_ws(&pp); if (*pp == ':') pp++;
                        js_int(&pp); cnt++;
                        js_skip_ws(&pp); if (*pp == ',') pp++;
                    }
                    t->vocab_size = cnt;
                    t->vocab = (TokEntry *)calloc((size_t)cnt, sizeof *t->vocab);
                    /* Hash table: power-of-2 at 2× */
                    t->ht_cap = 1;
                    while (t->ht_cap < cnt * 2) t->ht_cap <<= 1;
                    t->ht = (TokHEntry *)calloc((size_t)t->ht_cap, sizeof *t->ht);

                    /* Second pass: fill */
                    while (js_peek(&p) != '}' && *p) {
                        char raw[TOK_MAX_STR * 3]; js_string(&p, raw, sizeof raw);
                        js_skip_ws(&p); if (*p == ':') p++;
                        int32_t id = (int32_t)js_int(&p);
                        if (id >= 0 && id < t->vocab_size) {
                            t->vocab[id].id = id;
                            char dec[TOK_MAX_STR];
                            gpt2_byte_decode(raw, dec, sizeof dec);
                            strncpy(t->vocab[id].str, dec, TOK_MAX_STR - 1);
                        }
                        js_skip_ws(&p); if (*p == ',') p++;
                    }
                    if (*p == '}') p++;

                    /* Build reverse hash after vocab is filled */
                    for (int32_t i = 0; i < t->vocab_size; i++)
                        ht_insert(t, t->vocab[i].str, i);

                    /* Find byte tokens */
                    for (int i = 0; i < 256; i++) {
                        char bs[8]; snprintf(bs, sizeof bs, "<0x%02X>", i);
                        int32_t bid = ht_lookup(t, bs);
                        if (bid >= 0) t->byte_tok[i] = bid;
                    }

                } else if (strcmp(mkey, "merges") == 0) {
                    /* [ "tok1 tok2", ... ] */
                    if (js_peek(&p) != '[') { js_skip_value(&p); goto next_model; }
                    p++;
                    /* Count merges */
                    const char *pp2 = p;
                    int32_t mc = 0;
                    while (js_peek(&pp2) != ']' && *pp2) {
                        char ms[TOK_MAX_STR * 2]; js_string(&pp2, ms, sizeof ms);
                        mc++; js_skip_ws(&pp2); if (*pp2 == ',') pp2++;
                    }
                    t->merges = (BpeMerge *)malloc((size_t)mc * sizeof *t->merges);
                    t->n_merges = mc;
                    for (int32_t mi = 0; mi < mc; mi++) {
                        char ms[TOK_MAX_STR * 2]; js_string(&p, ms, sizeof ms);
                        char *sp = strchr(ms, ' ');
                        if (sp) {
                            *sp = '\0';
                            t->merges[mi].l    = ht_lookup(t, ms);
                            t->merges[mi].r    = ht_lookup(t, sp + 1);
                            t->merges[mi].rank = mi;
                        }
                        js_skip_ws(&p); if (*p == ',') p++;
                    }
                    if (*p == ']') p++;
                } else {
                    js_skip_value(&p);
                }
next_model:
                js_skip_ws(&p); if (*p == ',') p++;
            }
            if (*p == '}') p++;

        } else if (strcmp(key, "added_tokens") == 0) {
            /* [ { "id": n, "content": "str", "special": true }, ... ] */
            if (js_peek(&p) != '[') { js_skip_value(&p); goto next_top; }
            p++;
            while (js_peek(&p) != ']' && *p) {
                if (js_peek(&p) != '{') { js_skip_value(&p); goto next_added; }
                p++;
                int32_t id = -1; char content[TOK_MAX_STR] = {0}; int special = 0;
                while (js_peek(&p) != '}' && *p) {
                    char ak[64]; js_string(&p, ak, sizeof ak);
                    js_skip_ws(&p); if (*p == ':') p++;
                    if (strcmp(ak, "id") == 0) id = (int32_t)js_int(&p);
                    else if (strcmp(ak, "content") == 0) js_string(&p, content, sizeof content);
                    else if (strcmp(ak, "special") == 0) {
                        js_skip_ws(&p);
                        if (strncmp(p, "true", 4) == 0) { special = 1; p += 4; }
                        else if (strncmp(p, "false", 5) == 0) { special = 0; p += 5; }
                        else js_skip_value(&p);
                    } else js_skip_value(&p);
                    js_skip_ws(&p); if (*p == ',') p++;
                }
                if (*p == '}') p++;
                if (id >= 0 && id < t->vocab_size) {
                    strncpy(t->vocab[id].str, content, TOK_MAX_STR - 1);
                    t->vocab[id].special = special;
                    /* special token classification */
                    if (strstr(content, "<bos>") || strstr(content, "<s>") || strstr(content, "<|startoftext|>"))
                        t->bos_id = id;
                    if (strstr(content, "<eos>") || strstr(content, "</s>") || strstr(content, "<|endoftext|>"))
                        t->eos_id = id;
                    if (strstr(content, "<unk>")) t->unk_id = id;
                    if (strstr(content, "<pad>")) t->pad_id = id;
                }
next_added:
                js_skip_ws(&p); if (*p == ',') p++;
            }
            if (*p == ']') p++;

        } else {
            js_skip_value(&p);
        }
next_top:
        js_skip_ws(&p); if (*p == ',') p++;
    }

    free(buf);
    return t;

fail:
    free(buf);
    free(t->vocab);
    free(t->merges);
    free(t->ht);
    free(t);
    return NULL;
}

void tok_free(Tokenizer *t) {
    if (!t) return;
    free(t->vocab); free(t->merges); free(t->ht);
    free(t);
}

/* ── BPE encode ──────────────────────────────────────────────────────── */

/* Pair priority: lowest rank = first to merge */
typedef struct { int32_t l, r, rank; } Pair;

static int pair_cmp(const void *a, const void *b) {
    return ((Pair *)a)->rank - ((Pair *)b)->rank;
}

/* Encode a single pre-tokenized word piece (UTF-8, no spaces) */
static int32_t *encode_piece(const Tokenizer *t, const char *s, int *out_n) {
    /* Initialize: one token per byte or per UTF-8 char */
    int32_t *seq = NULL; int n = 0, cap = 0;
#define PUSH(v) do { if (n >= cap) { cap = cap ? cap*2 : 8; seq = realloc(seq, (size_t)cap * sizeof *seq); } seq[n++] = (v); } while (0)

    const uint8_t *u = (const uint8_t *)s;
    while (*u) {
        /* Try to find longest matching vocab token at this position */
        int32_t best_id = -1; int best_len = 0;
        for (int len = strlen(s); len > 0; len--) {
            /* Check exact string match */
            char sub[TOK_MAX_STR];
            if (len >= TOK_MAX_STR) { len = TOK_MAX_STR - 1; }
            memcpy(sub, u, (size_t)len); sub[len] = '\0';
            int32_t id = ht_lookup(t, sub);
            if (id >= 0) { best_id = id; best_len = len; break; }
        }
        if (best_id >= 0) { PUSH(best_id); u += best_len; }
        else {
            /* byte fallback */
            int32_t bid = t->byte_tok[*u];
            PUSH(bid >= 0 ? bid : (t->unk_id >= 0 ? t->unk_id : 0));
            u++;
        }
    }

    /* BPE merge loop */
    int changed = 1;
    while (changed && n > 1) {
        changed = 0;
        /* Find best adjacent pair */
        int best_rank = INT32_MAX; int best_i = -1;
        for (int i = 0; i < n - 1; i++) {
            /* linear scan of merges; for large vocabularies a prebuilt rank table is better */
            for (int32_t mi = 0; mi < t->n_merges; mi++) {
                if (t->merges[mi].l == seq[i] && t->merges[mi].r == seq[i+1]) {
                    if (t->merges[mi].rank < best_rank) {
                        best_rank = t->merges[mi].rank; best_i = i;
                    }
                    break;
                }
            }
        }
        if (best_i < 0) break;
        /* Apply merge: produce combined token id */
        char combined[TOK_MAX_STR * 2];
        snprintf(combined, sizeof combined, "%s%s",
                 t->vocab[seq[best_i]].str, t->vocab[seq[best_i+1]].str);
        int32_t merged_id = ht_lookup(t, combined);
        if (merged_id < 0) break;
        seq[best_i] = merged_id;
        memmove(&seq[best_i+1], &seq[best_i+2], (size_t)(n - best_i - 2) * sizeof *seq);
        n--;
        changed = 1;
    }

    *out_n = n;
    return seq;
#undef PUSH
}

/* ── GPT-2 pre-tokenizer regex approximation ─────────────────────────── *
 * Full regex: 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+
 * We approximate with a simple ASCII splitter that handles the common cases. */
static int is_alpha_utf8(const uint8_t *p) {
    return isalpha(*p) || *p >= 0x80;  /* treat multibyte as alpha */
}
static int is_digit(const uint8_t *p) { return isdigit(*p); }

int32_t *tok_encode(const Tokenizer *t, const char *text, int *out_n, int add_bos) {
    int32_t *result = NULL; int rn = 0, rcap = 0;
#define RPUSH(v) do { if (rn >= rcap) { rcap = rcap ? rcap*2 : 64; result = realloc(result, (size_t)rcap * sizeof *result); } result[rn++] = (v); } while (0)

    if (add_bos && t->bos_id >= 0) RPUSH(t->bos_id);

    const uint8_t *p = (const uint8_t *)text;
    while (*p) {
        /* skip leading whitespace, track as space prefix */
        int has_space = 0;
        while (*p == ' ' || *p == '\t') { has_space = 1; p++; }
        if (!*p) break;

        /* Collect a "word" chunk: letters, digits, or punctuation run */
        const uint8_t *start = p;
        int piece_type = 0; /* 0=alpha, 1=digit, 2=punct */
        if (is_alpha_utf8(p)) piece_type = 0;
        else if (is_digit(p)) piece_type = 1;
        else piece_type = 2;

        while (*p) {
            if (piece_type == 0 && !is_alpha_utf8(p)) break;
            if (piece_type == 1 && !is_digit(p)) break;
            if (piece_type == 2 && (is_alpha_utf8(p) || is_digit(p) || *p == ' ')) break;
            /* advance UTF-8 */
            if (*p >= 0xF0) p += 4;
            else if (*p >= 0xE0) p += 3;
            else if (*p >= 0xC0) p += 2;
            else p++;
        }
        size_t chunk_len = (size_t)(p - start);

        /* Prepend space if needed (GPT-2 style: space is part of the token) */
        char piece[TOK_MAX_STR * 2];
        size_t off = 0;
        if (has_space && piece_type != 2) { piece[0] = ' '; off = 1; }
        if (chunk_len + off >= sizeof piece) chunk_len = sizeof piece - off - 1;
        memcpy(piece + off, start, chunk_len);
        piece[off + chunk_len] = '\0';

        int32_t id = ht_lookup(t, piece);
        if (id >= 0) {
            RPUSH(id);
        } else {
            /* BPE-encode the piece */
            int pn; int32_t *ptoks = encode_piece(t, piece, &pn);
            for (int i = 0; i < pn; i++) RPUSH(ptoks[i]);
            free(ptoks);
        }
    }

    *out_n = rn;
    return result;
#undef RPUSH
}

/* ── Decode token id → string ────────────────────────────────────────── */
const char *tok_decode_id(const Tokenizer *t, int32_t id) {
    if (id < 0 || id >= t->vocab_size) return "";
    return t->vocab[id].str;
}

/* Decode token sequence to UTF-8 string (caller frees) */
char *tok_decode(const Tokenizer *t, const int32_t *ids, int n) {
    size_t total = 0;
    for (int i = 0; i < n; i++) total += strlen(tok_decode_id(t, ids[i]));
    char *out = (char *)malloc(total + 1);
    if (!out) return NULL;
    char *p = out;
    for (int i = 0; i < n; i++) {
        const char *s = tok_decode_id(t, ids[i]);
        size_t l = strlen(s);
        memcpy(p, s, l); p += l;
    }
    *p = '\0';
    return out;
}
