/* serve.c — HTTP server + OpenAI/Anthropic-compatible API for Pulsar.
 *
 * Single-threaded, non-blocking HTTP/1.1 server on a TCP socket.
 * Handles:
 *   POST /v1/chat/completions   (OpenAI)
 *   POST /v1/completions        (OpenAI legacy)
 *   GET  /v1/models             (OpenAI)
 *   POST /v1/messages           (Anthropic)
 *
 * Streaming via Server-Sent Events (text/event-stream) and non-streaming
 * JSON responses. No external HTTP library — raw POSIX sockets.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdarg.h>
#include <errno.h>
#include <time.h>
#include <math.h>

#ifdef _WIN32
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  pragma comment(lib, "ws2_32.lib")
   typedef SOCKET sock_t;
#  define SOCK_CLOSE closesocket
#  define SOCK_INVALID INVALID_SOCKET
#else
#  include <unistd.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <sys/socket.h>
#  include <arpa/inet.h>
#  include <fcntl.h>
   typedef int sock_t;
#  define SOCK_CLOSE close
#  define SOCK_INVALID (-1)
#endif

/* ── Minimal dynamic string ──────────────────────────────────────────── */
typedef struct { char *d; size_t n, cap; } Str;
static void str_append(Str *s, const char *p, size_t len) {
    if (s->n + len + 1 > s->cap) {
        s->cap = s->cap ? s->cap * 2 : 4096;
        while (s->cap < s->n + len + 1) s->cap *= 2;
        s->d = (char *)realloc(s->d, s->cap);
    }
    memcpy(s->d + s->n, p, len); s->n += len; s->d[s->n] = '\0';
}
static void str_printf(Str *s, const char *fmt, ...) {
    char buf[4096]; va_list ap; va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof buf, fmt, ap); va_end(ap);
    if (n > 0) str_append(s, buf, (size_t)n);
}
static void str_free(Str *s) { free(s->d); memset(s, 0, sizeof *s); }

/* ── JSON escape helper ──────────────────────────────────────────────── */
static void json_escape(Str *out, const char *s) {
    str_append(out, "\"", 1);
    while (*s) {
        switch (*s) {
            case '"':  str_append(out, "\\\"", 2); break;
            case '\\': str_append(out, "\\\\", 2); break;
            case '\n': str_append(out, "\\n",  2); break;
            case '\r': str_append(out, "\\r",  2); break;
            case '\t': str_append(out, "\\t",  2); break;
            default:   str_append(out, s, 1); break;
        }
        s++;
    }
    str_append(out, "\"", 1);
}

/* ── Minimal JSON parser (extract values from request body) ─────────── */
/* Returns pointer inside src to string value of key, copies into out[cap] */
static int json_get_str(const char *src, const char *key, char *out, int cap) {
    char search[256]; snprintf(search, sizeof search, "\"%s\"", key);
    const char *p = strstr(src, search);
    if (!p) return 0;
    p += strlen(search);
    while (*p == ' ' || *p == ':') p++;
    if (*p == '"') { p++; int n = 0;
        while (*p && *p != '"' && n < cap-1) {
            if (*p == '\\') { p++; if (*p) out[n++] = *p; p++; } else out[n++] = *p++;
        }
        out[n] = '\0'; return 1;
    }
    return 0;
}
static double json_get_float(const char *src, const char *key, double def) {
    char search[256]; snprintf(search, sizeof search, "\"%s\"", key);
    const char *p = strstr(src, search);
    if (!p) return def;
    p += strlen(search);
    while (*p == ' ' || *p == ':') p++;
    if (*p == '-' || (*p >= '0' && *p <= '9')) return atof(p);
    return def;
}
static int64_t json_get_int(const char *src, const char *key, int64_t def) {
    char search[256]; snprintf(search, sizeof search, "\"%s\"", key);
    const char *p = strstr(src, search);
    if (!p) return def;
    p += strlen(search);
    while (*p == ' ' || *p == ':') p++;
    if (*p == '-' || (*p >= '0' && *p <= '9')) return atoll(p);
    return def;
}

/* Extract first "content" field inside the first "messages" entry */
static int json_get_last_user_msg(const char *src, char *out, int cap) {
    /* Find "messages" array and extract last user message content */
    const char *p = strstr(src, "\"messages\"");
    if (!p) return 0;
    p = strchr(p, '[');
    if (!p) return 0;

    const char *last_content = NULL;
    while ((p = strstr(p, "\"content\"")) != NULL) {
        p += strlen("\"content\"");
        while (*p == ' ' || *p == ':') p++;
        if (*p == '"') last_content = p;
        p++;
    }
    if (!last_content) return 0;

    const char *q = last_content + 1;
    int n = 0;
    while (*q && *q != '"' && n < cap - 1) {
        if (*q == '\\') { q++; if (*q) out[n++] = *q; q++; } else out[n++] = *q++;
    }
    out[n] = '\0';
    return n > 0;
}

/* ── HTTP primitives ─────────────────────────────────────────────────── */
static void send_all(sock_t fd, const char *data, size_t len) {
    while (len > 0) {
#ifdef _WIN32
        int sent = send(fd, data, (int)len, 0);
#else
        ssize_t sent = send(fd, data, len, MSG_NOSIGNAL);
#endif
        if (sent <= 0) return;
        data += sent; len -= (size_t)sent;
    }
}

static void http_respond(sock_t fd, int status, const char *ctype,
                         const char *body, size_t blen) {
    char header[512];
    int hlen = snprintf(header, sizeof header,
        "HTTP/1.1 %d OK\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n",
        status, ctype, blen);
    send_all(fd, header, (size_t)hlen);
    send_all(fd, body, blen);
}

static void http_error(sock_t fd, int code, const char *msg) {
    char body[256];
    int blen = snprintf(body, sizeof body,
        "{\"error\":{\"code\":%d,\"message\":\"%s\"}}", code, msg);
    http_respond(fd, code, "application/json", body, (size_t)blen);
}

static void send_sse(int fd, const char *data) {
    Str s = {0};
    str_printf(&s, "data: %s\n\n", data);
    send_all((sock_t)fd, s.d, s.n);
    str_free(&s);
}

static void send_sse_done(int fd) {
    send_all((sock_t)fd, "data: [DONE]\n\n", 14);
}

/* ── Shared types ────────────────────────────────────────────────────── */
#include "../include/pulsar.h"

/* ── Route handlers ──────────────────────────────────────────────────── */
static void handle_chat_completions(int fd, const char *body, size_t blen,
                                    PulsarCtx *ctx, GenerateFn gen,
                                    const char *model_id) {
    (void)blen;
    GenerateParams p = {
        .max_tokens  = (int)json_get_int(body, "max_tokens", 512),
        .temperature = (float)json_get_float(body, "temperature", 0.7),
        .top_p       = (float)json_get_float(body, "top_p", 0.95),
        .top_k       = (int)json_get_int(body, "top_k", 40),
        .min_p       = (float)json_get_float(body, "min_p", 0.0),
        .rep_penalty = (float)json_get_float(body, "repetition_penalty", 1.0),
        .seed        = (uint64_t)json_get_int(body, "seed", 0),
        .stream      = (int)json_get_int(body, "stream", 0),
    };
    if (!json_get_last_user_msg(body, p.prompt, sizeof p.prompt)) {
        http_error(fd, 400, "missing messages[].content"); return;
    }

    if (p.stream) {
        char header[512];
        int hlen = snprintf(header, sizeof header,
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Transfer-Encoding: chunked\r\n\r\n");
        send_all(fd, header, (size_t)hlen);
    }
    gen(ctx, &p, fd, p.stream, model_id);
}

static void handle_completions(int fd, const char *body, size_t blen,
                                PulsarCtx *ctx, GenerateFn gen,
                                const char *model_id) {
    (void)blen;
    GenerateParams p = {
        .max_tokens  = (int)json_get_int(body, "max_tokens", 512),
        .temperature = (float)json_get_float(body, "temperature", 0.7),
        .top_p       = (float)json_get_float(body, "top_p", 0.95),
        .top_k       = (int)json_get_int(body, "top_k", 40),
        .min_p       = (float)json_get_float(body, "min_p", 0.0),
        .rep_penalty = (float)json_get_float(body, "repetition_penalty", 1.0),
        .seed        = (uint64_t)json_get_int(body, "seed", 0),
        .stream      = (int)json_get_int(body, "stream", 0),
    };
    if (!json_get_str(body, "prompt", p.prompt, sizeof p.prompt)) {
        http_error(fd, 400, "missing prompt"); return;
    }
    gen(ctx, &p, fd, p.stream, model_id);
}

static void handle_models(int fd, const char *model_id) {
    char body[2048];
    int blen = snprintf(body, sizeof body,
        "{\"object\":\"list\",\"data\":[{"
        "\"id\":\"%s\","
        "\"object\":\"model\","
        "\"created\":1700000000,"
        "\"owned_by\":\"pulsar\""
        "}]}", model_id);
    http_respond(fd, 200, "application/json", body, (size_t)blen);
}

static void handle_anthropic_messages(int fd, const char *body, size_t blen,
                                      PulsarCtx *ctx, GenerateFn gen,
                                      const char *model_id) {
    /* Anthropic: same routing, just extract prompt from messages[].content */
    handle_chat_completions(fd, body, blen, ctx, gen, model_id);
}

/* ── HTTP request parser ─────────────────────────────────────────────── */
typedef struct {
    char method[8];
    char path[256];
    char *body;
    size_t body_len;
} HttpReq;

static int parse_request(const char *raw, size_t rlen, HttpReq *req) {
    (void)rlen;
    /* METHOD PATH HTTP/1.x\r\n */
    if (sscanf(raw, "%7s %255s", req->method, req->path) != 2) return -1;
    /* Find body after \r\n\r\n */
    const char *body_start = strstr(raw, "\r\n\r\n");
    if (!body_start) return -1;
    req->body = (char *)(body_start + 4);
    /* Content-Length */
    const char *cl = strstr(raw, "Content-Length:");
    req->body_len = cl ? (size_t)atoll(cl + 15) : strlen(req->body);
    return 0;
}

/* ── Main serve loop ─────────────────────────────────────────────────── */
int pulsar_serve(const char *host, int port, PulsarCtx *ctx,
                 GenerateFn gen, const char *model_id) {
#ifdef _WIN32
    WSADATA wsa; WSAStartup(MAKEWORD(2,2), &wsa);
#endif
    sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == SOCK_INVALID) { perror("socket"); return -1; }

    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char *)&yes, sizeof yes);

    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)port);
    addr.sin_addr.s_addr = host ? inet_addr(host) : INADDR_ANY;

    if (bind(srv, (struct sockaddr *)&addr, sizeof addr) < 0) { perror("bind"); return -1; }
    if (listen(srv, 16) < 0) { perror("listen"); return -1; }

    fprintf(stderr, "\npulsar: listening on %s:%d\n",
            host ? host : "0.0.0.0", port);
    fprintf(stderr, "  OpenAI API  → http://%s:%d/v1/\n",
            host ? host : "localhost", port);
    fprintf(stderr, "  Anthropic   → http://%s:%d/v1/messages\n\n",
            host ? host : "localhost", port);

    char buf[131072];

    while (1) {
        sock_t cli = accept(srv, NULL, NULL);
        if (cli == SOCK_INVALID) continue;

        /* TCP_NODELAY for lower latency on streaming */
#ifndef _WIN32
        int nodelay = 1;
        setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof nodelay);
#endif

#ifdef _WIN32
        int rcvd = recv(cli, buf, sizeof buf - 1, 0);
#else
        ssize_t rcvd = recv(cli, buf, sizeof buf - 1, 0);
#endif
        if (rcvd <= 0) { SOCK_CLOSE(cli); continue; }
        buf[rcvd] = '\0';

        HttpReq req = {0};
        if (parse_request(buf, (size_t)rcvd, &req) < 0) {
            http_error(cli, 400, "bad request"); SOCK_CLOSE(cli); continue;
        }

        /* OPTIONS (CORS preflight) */
        if (strcmp(req.method, "OPTIONS") == 0) {
            const char *opt =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: POST,GET,OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type,Authorization\r\n"
                "Content-Length: 0\r\n\r\n";
            send_all(cli, opt, strlen(opt));
            SOCK_CLOSE(cli); continue;
        }

        int ifd = (int)cli;  /* safe on POSIX; on Windows we pass the value as int */
        if (strcmp(req.method, "GET") == 0 && strcmp(req.path, "/v1/models") == 0) {
            handle_models(ifd, model_id);
        } else if (strcmp(req.method, "GET") == 0 &&
                   (strcmp(req.path, "/health") == 0 || strcmp(req.path, "/") == 0)) {
            const char *ok = "{\"status\":\"ok\"}";
            http_respond(cli, 200, "application/json", ok, strlen(ok));
        } else if (strcmp(req.method, "POST") == 0 &&
                   strcmp(req.path, "/v1/chat/completions") == 0) {
            handle_chat_completions(ifd, req.body, req.body_len, ctx, gen, model_id);
        } else if (strcmp(req.method, "POST") == 0 &&
                   strcmp(req.path, "/v1/completions") == 0) {
            handle_completions(ifd, req.body, req.body_len, ctx, gen, model_id);
        } else if (strcmp(req.method, "POST") == 0 &&
                   strcmp(req.path, "/v1/messages") == 0) {
            handle_anthropic_messages(ifd, req.body, req.body_len, ctx, gen, model_id);
        } else {
            http_error(cli, 404, "not found");
        }

        SOCK_CLOSE(cli);
    }

    SOCK_CLOSE(srv);
    return 0;
}

/* ── SSE helpers used by main.c's generate callback ─────────────────── */
void serve_emit_chunk(int fd, const char *text, const char *model_id,
                      int is_first) {
    /* OpenAI streaming format */
    Str data = {0};
    str_printf(&data,
        "{\"id\":\"chatcmpl-pulsar\","
        "\"object\":\"chat.completion.chunk\","
        "\"model\":\"%s\","
        "\"choices\":[{\"index\":0,\"delta\":{", model_id);
    if (is_first) str_append(&data, "\"role\":\"assistant\",", 19);
    str_printf(&data, "\"content\":");
    json_escape(&data, text);
    str_append(&data, "},\"finish_reason\":null}]}", 24);
    send_sse(fd, data.d);
    str_free(&data);
}

void serve_emit_final(int fd, const char *full_text, const char *model_id,
                      int n_prompt, int n_gen, int stream) {
    if (fd < 0) return;  /* non-serve mode */
    if (stream) {
        Str data = {0};
        str_printf(&data,
            "{\"id\":\"chatcmpl-pulsar\","
            "\"object\":\"chat.completion.chunk\","
            "\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{},"
            "\"finish_reason\":\"stop\"}],"
            "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d}}",
            model_id, n_prompt, n_gen);
        send_sse(fd, data.d);
        str_free(&data);
        send_sse_done(fd);
    } else {
        Str resp = {0};
        str_printf(&resp,
            "{\"id\":\"chatcmpl-pulsar\","
            "\"object\":\"chat.completion\","
            "\"model\":\"%s\","
            "\"choices\":[{\"index\":0,"
            "\"message\":{\"role\":\"assistant\",\"content\":", model_id);
        json_escape(&resp, full_text);
        str_printf(&resp,
            "},\"finish_reason\":\"stop\"}],"
            "\"usage\":{\"prompt_tokens\":%d,"
            "\"completion_tokens\":%d,"
            "\"total_tokens\":%d}}",
            n_prompt, n_gen, n_prompt + n_gen);
        http_respond((sock_t)fd, 200, "application/json", resp.d, resp.n);
        str_free(&resp);
    }
}
