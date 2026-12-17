/* main.c — Pulsar CLI entry point.
 *
 * Usage:
 *   pulsar <model.gguf> [options]
 *   pulsar <model.gguf> -p "prompt text"           # single prompt
 *   pulsar <model.gguf> --serve [--port 8080]       # API server
 *   pulsar <model.gguf> --info                      # dump metadata
 *   pulsar <model.gguf> --chat                      # interactive chat
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <signal.h>

#ifdef _WIN32
#  include <windows.h>
#  include <io.h>
#  define isatty _isatty
#  define fileno _fileno
#else
#  include <unistd.h>
#  include <termios.h>
#endif

#include "../include/model.h"   /* for ModelConfig, model_is_moe */
#include "../include/pulsar.h"

/* Forward declarations from other TUs */
extern PulsarModel *pulsar_load(const char *path, size_t expert_cache_mb);
extern void         pulsar_free(PulsarModel *m);
extern int          forward_token(PulsarModel *m, int32_t token, int pos, float *logits_out);
extern ModelConfig *_pulsar_cfg(PulsarModel *m);

extern Tokenizer  *tok_load(const char *path);
extern void        tok_free(Tokenizer *t);
extern int32_t    *tok_encode(const Tokenizer *t, const char *text, int *out_n, int add_bos);
extern const char *tok_decode_id(const Tokenizer *t, int32_t id);
extern char       *tok_decode(const Tokenizer *t, const int32_t *ids, int n);

extern Rng     *sample_rng_new(uint64_t seed);
extern void     sample_rng_free(Rng *r);
extern int32_t  sample_token(float *logits, int n_vocab, const SampleParams *sp, Rng *rng);
extern int32_t  sample_greedy(const float *logits, int n);
extern void     sample_apply_rep_penalty(float *logits, int n_vocab,
                    const int32_t *last_tokens, int n_last, float penalty);

extern int   pulsar_serve(const char *host, int port, PulsarCtx *ctx,
                          GenerateFn gen, const char *model_id);
extern void  serve_emit_chunk(int fd, const char *text, const char *model_id, int is_first);
extern void  serve_emit_final(int fd, const char *full_text, const char *model_id,
                              int n_prompt, int n_gen, int stream);

static volatile int g_stop = 0;
static void on_sigint(int s) { (void)s; g_stop = 1; }

/* ── Config accessor wrapper ──────────────────────────────────────────── */
static ModelConfig *pulsar_model_config(PulsarModel *m) { return _pulsar_cfg(m); }

/* ── Generation ──────────────────────────────────────────────────────── */
#define MAX_REP_CTX 128

static void generate(PulsarCtx *ctx, const GenerateParams *p,
                     int fd, int stream, const char *model_id) {
    PulsarModel *m  = ctx->model;
    Tokenizer   *t  = ctx->tok;
    ModelConfig *cfg = pulsar_model_config(m);
    int          n_vocab = cfg->n_vocab;

    int n_prompt; int32_t *prompt_toks = tok_encode(t, p->prompt, &n_prompt, 1);
    if (!prompt_toks || n_prompt == 0) {
        if (stream) serve_emit_final(fd, "", model_id, 0, 0, 1);
        free(prompt_toks); return;
    }

    SampleParams sp = ctx->sp;
    sp.temperature = p->temperature > 0 ? p->temperature : ctx->sp.temperature;
    sp.top_p       = p->top_p > 0 ? p->top_p : ctx->sp.top_p;
    sp.top_k       = p->top_k > 0 ? p->top_k : ctx->sp.top_k;
    sp.min_p       = p->min_p > 0 ? p->min_p : ctx->sp.min_p;
    sp.rep_penalty = p->rep_penalty > 1.0f ? p->rep_penalty : ctx->sp.rep_penalty;

    Rng *rng = sample_rng_new(p->seed);

    float *logits = (float *)malloc((size_t)n_vocab * sizeof(float));
    int32_t rep_buf[MAX_REP_CTX];
    int rep_head = 0;

    /* Prefill prompt tokens */
    int pos = 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int i = 0; i < n_prompt && pos < ctx->n_ctx; i++, pos++) {
        forward_token(m, prompt_toks[i], pos, (i == n_prompt - 1) ? logits : NULL);
        rep_buf[rep_head % MAX_REP_CTX] = prompt_toks[i]; rep_head++;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double prefill_ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    if (fd < 0 && n_prompt > 1)
        fprintf(stderr, "[prefill %d tokens in %.0f ms, %.1f tok/s]\n",
                n_prompt, prefill_ms, n_prompt / (prefill_ms / 1e3));
    free(prompt_toks);

    /* Decode */
    int max_gen = p->max_tokens > 0 ? p->max_tokens : 512;
    if (max_gen > ctx->n_ctx - pos) max_gen = ctx->n_ctx - pos;

    char *full_resp = (char *)malloc(1);
    full_resp[0] = '\0';
    size_t full_len = 0;
    int n_gen = 0;
    int is_first = 1;

    for (int i = 0; i < max_gen && !g_stop; i++, n_gen++) {
        /* Apply repetition penalty */
        if (sp.rep_penalty > 1.0f) {
            int nr = rep_head < MAX_REP_CTX ? rep_head : MAX_REP_CTX;
            int32_t recent[MAX_REP_CTX];
            for (int j = 0; j < nr; j++)
                recent[j] = rep_buf[(rep_head - nr + j) % MAX_REP_CTX];
            sample_apply_rep_penalty(logits, n_vocab, recent, nr, sp.rep_penalty);
        }

        int32_t next_tok = (sp.temperature <= 0.0f)
            ? sample_greedy(logits, n_vocab)
            : sample_token(logits, n_vocab, &sp, rng);

        int32_t eos = cfg->eos_token_id;
        if (eos >= 0 && next_tok == eos) break;

        const char *piece = tok_decode_id(t, next_tok);
        size_t plen = strlen(piece);

        /* Append to full response */
        full_resp = (char *)realloc(full_resp, full_len + plen + 1);
        memcpy(full_resp + full_len, piece, plen + 1);
        full_len += plen;

        /* Stream chunk */
        if (stream && fd >= 0)
            serve_emit_chunk(fd, piece, model_id, is_first);
        else
            printf("%s", piece), fflush(stdout);

        is_first = 0;
        rep_buf[rep_head++ % MAX_REP_CTX] = next_tok;

        /* Forward next token */
        if (pos < ctx->n_ctx - 1)
            forward_token(m, next_tok, pos++, logits);
        else break;
    }

    if (!stream) printf("\n");

    /* Decode timing */
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double decode_ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6 - prefill_ms;
    if (fd < 0 && n_gen > 0)
        fprintf(stderr, "[decode  %d tokens in %.0f ms, %.1f tok/s]\n",
                n_gen, decode_ms, n_gen / (decode_ms / 1e3));

    serve_emit_final(fd, full_resp, model_id, n_prompt, n_gen, stream);
    free(full_resp);
    free(logits);
    sample_rng_free(rng);
}

/* Wrapper matching GenerateFn signature */
static void generate_fn(PulsarCtx *ctx, const GenerateParams *p,
                        int fd, int stream, const char *model_id) {
    generate(ctx, p, fd, stream, model_id);
}

/* ── Chat loop ───────────────────────────────────────────────────────── */
static void chat_loop(PulsarCtx *ctx) {
    printf("\npulsar — interactive chat  (Ctrl+C to exit)\n\n");
    char line[8192];
    while (!g_stop) {
        printf("User: "); fflush(stdout);
        if (!fgets(line, sizeof line, stdin)) break;
        size_t l = strlen(line);
        while (l > 0 && (line[l-1] == '\n' || line[l-1] == '\r')) line[--l] = '\0';
        if (l == 0) continue;

        ModelConfig *cfg = pulsar_model_config(ctx->model);
        GenerateParams gp = {
            .max_tokens  = 1024,
            .temperature = ctx->sp.temperature,
            .top_p       = ctx->sp.top_p,
            .top_k       = ctx->sp.top_k,
            .min_p       = ctx->sp.min_p,
            .rep_penalty = ctx->sp.rep_penalty,
            .seed        = 0,
            .stream      = 0,
        };
        strncpy(gp.prompt, line, sizeof gp.prompt - 1);
        printf("Assistant: ");
        generate(ctx, &gp, -1, 0, cfg->arch_str);
    }
}

/* ── Info dump ───────────────────────────────────────────────────────── */
static void dump_info(PulsarModel *m, const char *path) {
    ModelConfig *cfg = pulsar_model_config(m);
    printf("Model: %s\n", path);
    printf("  Architecture : %s\n", cfg->arch_str);
    printf("  Layers       : %d\n", cfg->n_layer);
    printf("  Heads        : %d Q  %d KV\n", cfg->n_head, cfg->n_head_kv);
    printf("  Embedding    : %d\n", cfg->n_embd);
    printf("  FFN size     : %d\n", cfg->n_ff);
    printf("  Context      : %d\n", cfg->n_ctx);
    printf("  Vocab        : %d\n", cfg->n_vocab);
    printf("  RoPE base    : %.0f\n", cfg->rope_freq_base);
    printf("  Norm eps     : %.2e\n", cfg->norm_rms_eps);
    if (model_is_moe(cfg)) {
        printf("  Experts      : %d total  %d active\n", cfg->n_expert, cfg->n_expert_used);
        printf("  Expert FF    : %d\n", cfg->n_ff_exp);
        if (cfg->n_expert_shared > 0)
            printf("  Shared exp.  : %d\n", cfg->n_expert_shared);
    }
    printf("  Size         : %.2f GB\n", cfg->size_gb);
}

/* ── main ────────────────────────────────────────────────────────────── */
static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s <model.gguf> [tokenizer.json] [options]\n\n"
        "Modes:\n"
        "  --chat                 Interactive chat (default)\n"
        "  -p <text>              Single prompt, then exit\n"
        "  --serve                HTTP API server\n"
        "  --info                 Print model metadata and exit\n\n"
        "Generation:\n"
        "  -n <int>               Max tokens to generate      [512]\n"
        "  -t <float>             Temperature                 [0.7]\n"
        "  --top-p <float>        Top-p (nucleus)             [0.95]\n"
        "  --top-k <int>          Top-k                       [40]\n"
        "  --min-p <float>        Min-p                       [0.0]\n"
        "  --rep-penalty <float>  Repetition penalty          [1.1]\n"
        "  --seed <int>           RNG seed (0=random)         [0]\n\n"
        "Server:\n"
        "  --host <addr>          Bind address                [127.0.0.1]\n"
        "  --port <int>           Port                        [8080]\n\n"
        "Cache:\n"
        "  --expert-cache <MB>    Expert RAM budget (MoE)     [2048]\n"
        "  --ctx <int>            Context length              [4096]\n",
        prog);
}

int main(int argc, char **argv) {
    if (argc < 2) { usage(argv[0]); return 1; }

    const char *model_path = argv[1];
    const char *tok_path   = NULL;

    /* defaults */
    int    mode_serve = 0, mode_info = 0, mode_chat = 1;
    char   single_prompt[65536] = {0};
    int    max_tokens   = 512;
    float  temperature  = 0.7f;
    float  top_p        = 0.95f;
    int    top_k        = 40;
    float  min_p        = 0.0f;
    float  rep_penalty  = 1.1f;
    uint64_t seed       = 0;
    const char *host    = "127.0.0.1";
    int    port         = 8080;
    size_t expert_cache = 2048;
    int    n_ctx        = 4096;

    for (int i = 2; i < argc; i++) {
#define NEXT_STR(out) do { if (++i >= argc) { fprintf(stderr, "missing arg\n"); return 1; } (out) = argv[i]; } while(0)
#define NEXT_INT(out) do { if (++i >= argc) { fprintf(stderr, "missing arg\n"); return 1; } (out) = atoi(argv[i]); } while(0)
#define NEXT_FLT(out) do { if (++i >= argc) { fprintf(stderr, "missing arg\n"); return 1; } (out) = (float)atof(argv[i]); } while(0)
        if (!strcmp(argv[i], "--serve"))       mode_serve = 1, mode_chat = 0;
        else if (!strcmp(argv[i], "--info"))   mode_info  = 1, mode_chat = 0;
        else if (!strcmp(argv[i], "--chat"))   mode_chat  = 1;
        else if (!strcmp(argv[i], "-p"))       { const char *parg = NULL; NEXT_STR(parg); strncpy(single_prompt, parg, sizeof single_prompt-1); mode_chat = 0; }
        else if (!strcmp(argv[i], "-n"))       NEXT_INT(max_tokens);
        else if (!strcmp(argv[i], "-t") || !strcmp(argv[i], "--temp")) NEXT_FLT(temperature);
        else if (!strcmp(argv[i], "--top-p"))  NEXT_FLT(top_p);
        else if (!strcmp(argv[i], "--top-k"))  NEXT_INT(top_k);
        else if (!strcmp(argv[i], "--min-p"))  NEXT_FLT(min_p);
        else if (!strcmp(argv[i], "--rep-penalty")) NEXT_FLT(rep_penalty);
        else if (!strcmp(argv[i], "--seed"))   { long long s; if (++i >= argc) return 1; s = atoll(argv[i]); seed = (uint64_t)s; }
        else if (!strcmp(argv[i], "--host"))   NEXT_STR(host);
        else if (!strcmp(argv[i], "--port"))   NEXT_INT(port);
        else if (!strcmp(argv[i], "--expert-cache")) { int ec; NEXT_INT(ec); expert_cache = (size_t)ec; }
        else if (!strcmp(argv[i], "--ctx"))    NEXT_INT(n_ctx);
        else if (argv[i][0] != '-' && !tok_path && i > 1) tok_path = argv[i];
        else { fprintf(stderr, "unknown option: %s\n", argv[i]); usage(argv[0]); return 1; }
#undef NEXT_STR
#undef NEXT_INT
#undef NEXT_FLT
    }

    /* Auto-detect tokenizer.json beside the model file */
    char tok_auto[4096] = {0};
    if (!tok_path) {
        strncpy(tok_auto, model_path, sizeof tok_auto - 20);
        char *slash = strrchr(tok_auto, '/');
        if (!slash) slash = strrchr(tok_auto, '\\');
        if (slash) *(slash + 1) = '\0'; else tok_auto[0] = '\0';
        strncat(tok_auto, "tokenizer.json", sizeof tok_auto - strlen(tok_auto) - 1);
        FILE *f = fopen(tok_auto, "r");
        if (f) { fclose(f); tok_path = tok_auto; }
    }

    signal(SIGINT, on_sigint);
    fprintf(stderr, "pulsar — loading %s\n", model_path);

    PulsarModel *model = pulsar_load(model_path, expert_cache);
    if (!model) { fprintf(stderr, "failed to load model\n"); return 1; }
    ModelConfig *cfg = pulsar_model_config(model);

    if (mode_info) { dump_info(model, model_path); pulsar_free(model); return 0; }

    if (!tok_path) {
        fprintf(stderr, "tokenizer.json not found — provide path as second argument\n");
        pulsar_free(model); return 1;
    }
    fprintf(stderr, "pulsar — loading tokenizer from %s\n", tok_path);
    Tokenizer *tok = tok_load(tok_path);
    if (!tok) { fprintf(stderr, "failed to load tokenizer\n"); pulsar_free(model); return 1; }

    PulsarCtx ctx = {
        .model = model,
        .tok   = tok,
        .sp    = {
            .temperature = temperature,
            .top_p       = top_p,
            .top_k       = top_k,
            .min_p       = min_p,
            .rep_penalty = rep_penalty,
            .seed        = seed,
        },
        .n_ctx = n_ctx > cfg->n_ctx ? cfg->n_ctx : n_ctx,
    };

    int rc = 0;
    if (mode_serve) {
        rc = pulsar_serve(host, port, &ctx, generate_fn, cfg->arch_str);
    } else if (single_prompt[0]) {
        GenerateParams gp = {
            .max_tokens  = max_tokens,
            .temperature = temperature,
            .top_p       = top_p,
            .top_k       = top_k,
            .min_p       = min_p,
            .rep_penalty = rep_penalty,
            .seed        = seed,
            .stream      = 0,
        };
        strncpy(gp.prompt, single_prompt, sizeof gp.prompt - 1);
        generate(&ctx, &gp, -1, 0, cfg->arch_str);
    } else if (mode_chat) {
        chat_loop(&ctx);
    }

    tok_free(tok);
    pulsar_free(model);
    return rc;
}
