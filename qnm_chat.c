/*
 * POKDARTIK NON-COMMERCIAL LICENSE (WITH COPYRIGHT HOLDER COMMERCIAL RIGHTS)
 * Hak Cipta (c) 2026 POKDARTIK. Seluruh hak cipta dilindungi undang-undang.
 * Dikembangkan oleh: Tim Riset Independent Rekayasa AI POKDARTIK
 * Kontak resmi: witiai@pokdartik.or.id
 *
 * 1. IZIN PENGGUNAAN NON-KOMERSIAL
 *    POKDARTIK memberikan izin terbatas, non-eksklusif, dan tidak dapat
 *    dipindahtangkan kepada siapa pun untuk mengakses, menyalin, memodifikasi,
 *    dan menjalankan karya ini (termasuk kode sumber, dokumentasi, dan berkas
 *    terkait) semata-mata untuk tujuan non-komersial, seperti riset pribadi,
 *    pembelajaran, pendidikan, dan pengujian lokal.
 *
 * 2. LARANGAN KOMERSIAL BAGI PIHAK KETIGA
 *    Pihak selain POKDARTIK dilarang menggunakan, menjual, menyewakan,
 *    melisensikan ulang, menyediakan sebagai layanan berbayar, atau
 *    mengomersialkan karya ini maupun karya turunannya—baik sebagian maupun
 *    seluruhnya, berdiri sendiri maupun terintegrasi—tanpa izin tertulis
 *    resmi dari POKDARTIK.
 *
 * 3. HAK EKSKLUSIF KOMERSIALISASI POKDARTIK
 *    Pembatasan pada Pasal 2 tidak berlaku bagi POKDARTIK. Sebagai pemegang
 *    hak cipta, POKDARTIK memiliki hak penuh dan eksklusif untuk menggunakan,
 *    mendistribusikan, melisensikan, atau mengomersialkan karya ini serta
 *    karya turunannya, baik secara mandiri maupun bersama pihak yang ditunjuk
 *    oleh POKDARTIK.
 *
 * 4. KEWAJIBAN ATRIBUSI & TANPA JAMINAN
 *    Setiap salinan atau modifikasi yang diizinkan wajib mempertahankan
 *    pemberitahuan hak cipta ini serta atribusi kepada Tim Riset Independent
 *    Rekayasa AI POKDARTIK. Karya ini diberikan "SEBAGAIMANA ADANYA" (AS IS)
 *    tanpa jaminan apa pun, tersurat maupun tersirat.
 */

/*
 * qnm_chat.c — Chat murni C (CPU-only) untuk berkas model .qnm
 * hasil konverter quant.py (format QNM1).
 * =====================================================================
 * Berkas .qnm berisi:
 *   [ magic "QNM1" ][ metadata_len ][ metadata TLV ]
 *   [ index_len ][ index JSON ][ payload tensor ]
 *
 * Metadata TLV menanam config.json, tokenizer.model, dan tokenizer_config.json
 * sehingga satu berkas sudah cukup untuk chat. Payload tensor dapat berupa:
 *   - q4m / qnm        : QnM blok 32 (bit 2/4/6/8/10/12)
 *   - fp4-split2       : INT4 skala f16 per blok, 2 nilai per U8 (quant4.py)
 *   - fp16-split4      : FP16 lossless, dipecah menjadi 4 aliran nibble
 *   - fp8-split2       : INT8 skala f16 per blok, dipecah menjadi 2 aliran nibble
 *   - raw              : tensor non-float apa adanya
 *
 * Fitur:
 *   - mmap berkas .qnm (tanpa menyalin bobot ke RAM)
 *   - parser container QNM1, metadata TLV, dan index JSON
 *   - tokenizer SentencePiece BPE dari tokenizer.model yang tertanam
 *   - arsitektur Gemma-2/3 (embed_scale, 4 norm per layer, GQA,
 *     sliding window per layer, q_norm/k_norm, lm_head tied)
 *   - arsitektur Llama 3 (RMSNorm, SwiGLU, RoPE, GQA, lm_head tied/untied)
 *   - KV-cache persisten antar giliran, pemangkasan giliran lama saat penuh
 *   - attention DR9 (default, mengikuti runtime.py) atau softmax
 *   - sampling temperature / top-k / top-p / repetition penalty
 *   - mode chat interaktif dan one-shot
 *   - kernel group per rentang baris: bobot INT4 (Q4M) via kernel AVX2
 *     (fallback SSE2 grouped), bobot INT8 (Q8M) via AVX2 grouped
 *   - Gemma4 (folder nvidia): per-layer embeddings (PLE), KV sharing antar-layer,
 *     MLP double-wide di layer shared, rope proportional parsial + v-norm
 *
 * Lingkungan:
 *   QNM_CHAT_EXACT=1        paksa dot Q4M x FP32 (paling presisi, lebih lambat)
 *   QNM_CHAT_NO_POPULATE=1  matikan prefault mmap (untuk model > RAM)
 *
 * Build:
 *   gcc -O3 -std=c11 -D_GNU_SOURCE -msse2 -pthread \
 *       -o qnm_chat qnm_chat.c qnm_runtime.c -lm
 *
 * Build (Linux/GCC):
 *   gcc -O3 -std=c11 -D_GNU_SOURCE -msse2 -pthread \
 *       -o qnm_chat qnm_chat.c qnm_runtime.c -lm
 *
 * Contoh:
 *   ./qnm_chat /home/witi/data/<model-qnm>/model.qnm -p "Halo, siapa kamu?"
 *
 * Catatan: aplikasi ini mandiri, tanpa dependensi runtime pihak ketiga.
 * Semua forward dan tokenizer diimplementasikan di berkas ini + qnm_runtime.c.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>
#include <stdarg.h>
#include <setjmp.h>
#include <math.h>
#include <time.h>
#include <errno.h>
#include <ctype.h>
#include <limits.h>
#ifndef _WIN32
#include <unistd.h>
#include <pthread.h>
#else
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <process.h>
#include <io.h>
#include <malloc.h>
#include <fcntl.h>
#endif

#ifndef _WIN32
#ifndef witi_isatty
#define witi_isatty(fd) isatty(fd)
#endif
#else
#ifndef witi_isatty
#define witi_isatty(fd) _isatty(fd)
#endif
#endif
#include <sys/stat.h>
#include <sys/types.h>

#include "qnm_runtime.h"

#ifdef _WIN32
#ifndef STDIN_FILENO
#define STDIN_FILENO 0
#endif
#ifndef PATH_MAX
#define PATH_MAX MAX_PATH
#endif
#ifndef S_ISREG
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif
#ifndef S_ISDIR
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#endif
#define witi_aligned_free(p) _aligned_free(p)
#define posix_memalign(pptr, align, sz)     ((*(pptr) = _aligned_malloc((sz), (align))) ? 0 : ENOMEM)
#define qnm_getpid() ((unsigned int)GetCurrentProcessId())

static ptrdiff_t witi_getline(char **lineptr, size_t *n, FILE *stream) {
    if (!lineptr || !n || !stream) return -1;
    if (!*lineptr || *n == 0) {
        *n = 256;
        *lineptr = (char *)malloc(*n);
        if (!*lineptr) return -1;
    }
    size_t pos = 0;
    for (;;) {
        int c = fgetc(stream);
        if (c == EOF) {
            if (pos == 0) return -1;
            break;
        }
        if (pos + 2 > *n) {
            size_t nc = (*n) * 2;
            char *np = (char *)realloc(*lineptr, nc);
            if (!np) return -1;
            *lineptr = np;
            *n = nc;
        }
        (*lineptr)[pos++] = (char)c;
        if (c == '\n') break;
    }
    (*lineptr)[pos] = '\0';
    return (ptrdiff_t)pos;
}
#else
#define witi_aligned_free(p) free(p)
#define qnm_getpid() ((unsigned int)getpid())
#endif

#ifndef QNM_ENGINE_H
#define QNM_ENGINE_H
#ifdef _WIN32
#define QNM_CALL __stdcall
#else
#define QNM_CALL
#endif
typedef void (QNM_CALL *qnm_token_cb)(const char *utf8, int len, void *user);
typedef void (QNM_CALL *qnm_log_cb)(const char *msg, void *user);
enum {
    QNM_STOP_EOS = 0,
    QNM_STOP_CANCEL = 1,
    QNM_STOP_CONTEXT = 2,
    QNM_STOP_LIMIT = 3,
    QNM_STOP_ERROR = 4
};
typedef struct {
    const char *model_path;
    const char *system;
    int         ctx;
    int         threads;
    float       temp;
    int         top_k;
    float       top_p;
    float       rep_penalty;
    int         rep_window;
    unsigned int seed;
    int         exact;
    int         act_q8;
} qnm_engine_options;
typedef struct {
    int    tokens;
    double seconds;
    double tokens_per_second;
    int    stop_reason;
    int    n_past;
    int    context_size;
} qnm_engine_stats;
#endif

#define QNM_CHAT_VERSION "3.0-qnm"
#define MAX_TENSORS       4096
#define MAX_THREADS       32
#define MAX_DIM           8

/* Mode pembobotan attention. Default: DR9 (sama dengan runtime.py). */
typedef enum {
    ATTN_DR9 = 0,
    ATTN_SOFTMAX
} AttentionMode;

static AttentionMode g_attention_mode = ATTN_DR9;

static const char *attention_name(AttentionMode m) {
    return m == ATTN_SOFTMAX ? "softmax" : "dr9";
}

/* â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
 *  UTILITAS UMUM
 * â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â• */
/* ── jembatan DLL ───────────────────────────────────────────────────────────
 * Saat dipakai sebagai DLL, fatal() tidak boleh exit(1): itu akan menutup
 * proses WinUI 3. Guard longjmp menangkap error saat init/generate. */
static jmp_buf  g_engine_jmp;
static int      g_engine_guard = 0;
static int      g_engine_ready = 0;
static char     g_engine_err[512] = "";
static char     g_engine_info[512] = "";
static qnm_log_cb g_log_cb = NULL;
static void       *g_log_ud = NULL;

static void engine_logf(const char *fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (g_log_cb) {
        g_log_cb(buf, g_log_ud);
    } else {
        fputs(buf, stderr);
        fflush(stderr);
    }
}

static void engine_set_err(const char *s) {
    snprintf(g_engine_err, sizeof(g_engine_err), "%s", s ? s : "error");
}

static void fatal(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    snprintf(g_engine_err, sizeof(g_engine_err), "qnm_chat: ");
    size_t n = strlen(g_engine_err);
    if (n < sizeof(g_engine_err))
        vsnprintf(g_engine_err + n, sizeof(g_engine_err) - n, fmt, ap);
    va_end(ap);

    if (!g_engine_guard) {
        fprintf(stderr, "%s\n", g_engine_err);
        exit(1);
    }
    longjmp(g_engine_jmp, 1);
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) fatal("kehabisan memori (%zu byte)", n);
    return p;
}

static void *xcalloc(size_t n, size_t s) {
    void *p = calloc(n ? n : 1, s ? s : 1);
    if (!p) fatal("kehabisan memori (%zu x %zu byte)", n, s);
    return p;
}

static void *xrealloc(void *p, size_t n) {
    void *q = realloc(p, n ? n : 1);
    if (!q) fatal("kehabisan memori (%zu byte)", n);
    return q;
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s);
    char *p = xmalloc(n + 1);
    memcpy(p, s, n + 1);
    return p;
}

#ifdef _WIN32
static double now_sec(void) {
    static LARGE_INTEGER freq;
    static int init = 0;
    LARGE_INTEGER ctr;
    if (!init) { QueryPerformanceFrequency(&freq); init = 1; }
    QueryPerformanceCounter(&ctr);
    return (double)ctr.QuadPart / (double)freq.QuadPart;
}
#else
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif


/* vektor id token yang bisa tumbuh */
typedef struct {
    int   *v;
    size_t n, cap;
} IdVec;

static void idvec_init(IdVec *a) {
    a->v = NULL; a->n = 0; a->cap = 0;
}

static void idvec_push(IdVec *a, int x) {
    if (a->n == a->cap) {
        a->cap = a->cap ? a->cap * 2 : 64;
        a->v = xrealloc(a->v, a->cap * sizeof(int));
    }
    a->v[a->n++] = x;
}

static void idvec_free(IdVec *a) {
    free(a->v);
    a->v = NULL; a->n = a->cap = 0;
}

/* buffer string yang bisa tumbuh */
typedef struct {
    char  *s;
    size_t n, cap;
} StrBuf;

static void sb_init(StrBuf *b) {
    b->s = NULL; b->n = 0; b->cap = 0;
}

static void sb_need(StrBuf *b, size_t extra) {
    if (b->n + extra + 1 > b->cap) {
        size_t nc = b->cap ? b->cap : 128;
        while (nc < b->n + extra + 1) nc *= 2;
        b->s = xrealloc(b->s, nc);
        b->cap = nc;
    }
}

static void sb_append_n(StrBuf *b, const char *s, size_t n) {
    sb_need(b, n);
    memcpy(b->s + b->n, s, n);
    b->n += n;
    b->s[b->n] = 0;
}

static void sb_append(StrBuf *b, const char *s) {
    sb_append_n(b, s, strlen(s));
}

static void sb_free(StrBuf *b) {
    free(b->s);
    b->s = NULL; b->n = b->cap = 0;
}

static void out_putc(unsigned char c) {
    fputc(c, stdout);
}

/* Token sink dipakai engine DLL; CLI tetap menulis ke stdout. */
static qnm_token_cb g_token_cb = NULL;
static void        *g_token_ud = NULL;
static volatile int g_cancel_req = 0;
static int          g_stream = 0;       /* --stream: flush stdout tiap token */

static void emit_token_bytes(const char *s, size_t n) {
    if (g_token_cb) {
        g_token_cb(s, (int)n, g_token_ud);
        return;
    }
    for (size_t i = 0; i < n; i++) out_putc((unsigned char)s[i]);
}

/* Peta balik GPT-2 byte<->unicode.
 * GPT-2/Llama BPE menyimpan byte mentah sebagai codepoint unicode:
 *   byte 33..126,161..172,174..255 -> codepoint sama
 *   byte lainnya (termasuk 0x0A, spasi 0x20) -> 256 + n
 * Tokenizer model menyimpan string UTF-8 dari codepoint ini; saat mencetak
 * kita harus mengembalikannya ke byte asli. */
static int gpt2_cp_to_byte(uint32_t cp, unsigned char *out) {
    /* Direct ranges */
    if (cp == 33 || (cp >= 35 && cp <= 126) || (cp >= 161 && cp <= 172) || (cp >= 174 && cp <= 255)) {
        *out = (unsigned char)cp;
        return 1;
    }
    /* Mapped range 256.. */
    if (cp >= 256 && cp <= 324) {
        /* Reconstruct: iterate the same algorithm */
        static int built = 0;
        static uint16_t rev[325]; /* cp -> byte+1, 0 = none */
        if (!built) {
            int n = 0;
            /* mark direct bytes */
            int direct[256] = {0};
            for (int b = 33; b <= 126; b++) direct[b] = 1;
            for (int b = 161; b <= 172; b++) direct[b] = 1;
            for (int b = 174; b <= 255; b++) direct[b] = 1;
            for (int b = 0; b < 256; b++) {
                if (!direct[b]) {
                    uint32_t mcp = (uint32_t)(256 + n);
                    if (mcp < 325) rev[mcp] = (uint16_t)(b + 1);
                    n++;
                }
            }
            built = 1;
        }
        if (cp < 325 && rev[cp]) { *out = (unsigned char)(rev[cp] - 1); return 1; }
    }
    return 0;
}

static uint32_t utf8_decode_one(const char *s, size_t n, size_t *used) {
    const unsigned char *p = (const unsigned char *)s;
    if (n == 0) { *used = 0; return 0; }
    unsigned char c = p[0];
    if (c < 0x80) { *used = 1; return c; }
    if ((c & 0xE0) == 0xC0 && n >= 2) { *used = 2; return ((uint32_t)(c & 0x1F) << 6) | (uint32_t)(p[1] & 0x3F); }
    if ((c & 0xF0) == 0xE0 && n >= 3) { *used = 3; return ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(p[1] & 0x3F) << 6) | (uint32_t)(p[2] & 0x3F); }
    if ((c & 0xF8) == 0xF0 && n >= 4) { *used = 4; return ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(p[1] & 0x3F) << 12) | ((uint32_t)(p[2] & 0x3F) << 6) | (uint32_t)(p[3] & 0x3F); }
    *used = 1;
    return c;
}

/* trim spasi ASCII di kedua ujung (setara filter trim template chat) */
static void trim_range(const char *s, size_t n, const char **out, size_t *out_n) {
    size_t a = 0, b = n;
    while (a < b && isspace((unsigned char)s[a])) a++;
    while (b > a && isspace((unsigned char)s[b - 1])) b--;
    *out = s + a;
    *out_n = b - a;
}

/* â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
 *  PARSER JSON (DOM) + ARENA
 * â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â• */
typedef enum {
    J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ
} JType;

typedef struct JVal JVal;
struct JVal {
    JType    t;
    double   num;
    int      b;
    char    *str;
    size_t   slen;

    JVal   **arr;
    size_t   alen, acap;

    char   **keys;
    JVal   **vals;
    size_t   olen, ocap;
};

typedef struct {
    char  *buf;
    size_t cap, used;
} Arena;

typedef struct {
    const char *p, *end;
    Arena      *a;
    int         err;
    int         depth;
} JParser;

static void *ar_alloc(Arena *a, size_t n) {
    n = (n + 15u) & ~(size_t)15u;
    if (!a->buf || a->used + n > a->cap) return NULL;
    void *p = a->buf + a->used;
    a->used += n;
    return p;
}

static JVal *jnew(JParser *ps, JType t) {
    JVal *v = (JVal *)ar_alloc(ps->a, sizeof(JVal));
    if (!v) { ps->err = 1; return NULL; }
    memset(v, 0, sizeof(*v));
    v->t = t;
    return v;
}

static void jws(JParser *ps) {
    while (ps->p < ps->end) {
        char c = *ps->p;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ps->p++;
        else break;
    }
}

static int hexval(int c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int parse_hex4(const char *s, uint32_t *out) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        int h = hexval((unsigned char)s[i]);
        if (h < 0) return 0;
        v = (v << 4) | (uint32_t)h;
    }
    *out = v;
    return 1;
}

static char *utf8_put(uint32_t cp, char *o) {
    if (cp <= 0x7Fu) {
        *o++ = (char)cp;
    } else if (cp <= 0x7FFu) {
        *o++ = (char)(0xC0u | (cp >> 6));
        *o++ = (char)(0x80u | (cp & 0x3Fu));
    } else if (cp <= 0xFFFFu) {
        *o++ = (char)(0xE0u | (cp >> 12));
        *o++ = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        *o++ = (char)(0x80u | (cp & 0x3Fu));
    } else {
        *o++ = (char)(0xF0u | (cp >> 18));
        *o++ = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        *o++ = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        *o++ = (char)(0x80u | (cp & 0x3Fu));
    }
    return o;
}

static char *jparse_string(JParser *ps, size_t *out_len) {
    if (ps->p >= ps->end || *ps->p != '"') { ps->err = 1; return NULL; }
    const char *start = ps->p + 1;
    const char *q = start;

    while (q < ps->end) {
        unsigned char c = (unsigned char)*q;
        if (c == '"') break;
        if (c == '\\') {
            q++;
            if (q >= ps->end) { ps->err = 1; return NULL; }
            if (*q == 'u') {
                if (q + 4 >= ps->end) { ps->err = 1; return NULL; }
                q += 5;
            } else {
                q++;
            }
        } else {
            q++;
        }
    }
    if (q >= ps->end) { ps->err = 1; return NULL; }

    size_t raw = (size_t)(q - start);
    char *out = (char *)ar_alloc(ps->a, raw + 1);
    if (!out) { ps->err = 1; return NULL; }

    char *o = out;
    const char *s = start;
    while (s < q) {
        unsigned char c = (unsigned char)*s++;
        if (c != '\\') {
            *o++ = (char)c;
            continue;
        }
        if (s >= q) { ps->err = 1; return NULL; }
        c = (unsigned char)*s++;
        switch (c) {
            case '"':  *o++ = '"';  break;
            case '\\': *o++ = '\\'; break;
            case '/':  *o++ = '/';  break;
            case 'b':  *o++ = '\b'; break;
            case 'f':  *o++ = '\f'; break;
            case 'n':  *o++ = '\n'; break;
            case 'r':  *o++ = '\r'; break;
            case 't':  *o++ = '\t'; break;
            case 'u': {
                if (s + 4 > q) { ps->err = 1; return NULL; }
                uint32_t cp = 0;
                if (!parse_hex4(s, &cp)) { ps->err = 1; return NULL; }
                s += 4;
                if (cp >= 0xD800u && cp <= 0xDBFFu &&
                    s + 6 <= q && s[0] == '\\' && s[1] == 'u') {
                    uint32_t lo = 0;
                    if (parse_hex4(s + 2, &lo) &&
                        lo >= 0xDC00u && lo <= 0xDFFFu) {
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                        s += 6;
                    }
                }
                if (cp == 0 || (cp >= 0xD800u && cp <= 0xDFFFu) || cp > 0x10FFFFu)
                    cp = 0xFFFDu;
                o = utf8_put(cp, o);
                break;
            }
            default:
                ps->err = 1;
                return NULL;
        }
    }
    *o = 0;
    ps->p = q + 1;
    if (out_len) *out_len = (size_t)(o - out);
    return out;
}

static JVal *jparse_value(JParser *ps, int depth);

static int jarr_push(JParser *ps, JVal *a, JVal *item) {
    if (a->alen == a->acap) {
        size_t nc = a->acap ? a->acap * 2 : 8;
        JVal **nv = (JVal **)ar_alloc(ps->a, nc * sizeof(JVal *));
        if (!nv) { ps->err = 1; return 0; }
        if (a->arr) memcpy(nv, a->arr, a->alen * sizeof(JVal *));
        a->arr = nv;
        a->acap = nc;
    }
    a->arr[a->alen++] = item;
    return 1;
}

static int jobj_push(JParser *ps, JVal *o, char *key, JVal *val) {
    if (o->olen == o->ocap) {
        size_t nc = o->ocap ? o->ocap * 2 : 8;
        char **nk = (char **)ar_alloc(ps->a, nc * sizeof(char *));
        JVal **nv = (JVal **)ar_alloc(ps->a, nc * sizeof(JVal *));
        if (!nk || !nv) { ps->err = 1; return 0; }
        if (o->keys) {
            memcpy(nk, o->keys, o->olen * sizeof(char *));
            memcpy(nv, o->vals, o->olen * sizeof(JVal *));
        }
        o->keys = nk;
        o->vals = nv;
        o->ocap = nc;
    }
    o->keys[o->olen] = key;
    o->vals[o->olen] = val;
    o->olen++;
    return 1;
}

static JVal *jparse_number(JParser *ps) {
    char tmp[96];
    size_t n = 0;
    const char *s = ps->p;

    while (s < ps->end && n + 1 < sizeof(tmp)) {
        char c = *s;
        if ((c >= '0' && c <= '9') || c == '-' || c == '+' ||
            c == '.' || c == 'e' || c == 'E') {
            tmp[n++] = c;
            s++;
        } else {
            break;
        }
    }
    if (n == 0) { ps->err = 1; return NULL; }
    tmp[n] = 0;
    char *ep = NULL;
    errno = 0;
    double v = strtod(tmp, &ep);
    if (ep == tmp) { ps->err = 1; return NULL; }

    JVal *jv = jnew(ps, J_NUM);
    if (!jv) return NULL;
    jv->num = v;
    ps->p = s;
    return jv;
}

static JVal *jparse_value(JParser *ps, int depth) {
    if (depth > 64) { ps->err = 1; return NULL; }
    jws(ps);
    if (ps->p >= ps->end) { ps->err = 1; return NULL; }

    char c = *ps->p;
    if (c == '"') {
        size_t n = 0;
        char *s = jparse_string(ps, &n);
        if (!s) return NULL;
        JVal *v = jnew(ps, J_STR);
        if (!v) return NULL;
        v->str = s;
        v->slen = n;
        return v;
    }
    if (c == '{') {
        JVal *o = jnew(ps, J_OBJ);
        if (!o) return NULL;
        ps->p++;
        jws(ps);
        if (ps->p < ps->end && *ps->p == '}') { ps->p++; return o; }
        for (;;) {
            jws(ps);
            size_t kn = 0;
            char *k = jparse_string(ps, &kn);
            if (!k) return NULL;
            (void)kn;
            jws(ps);
            if (ps->p >= ps->end || *ps->p != ':') { ps->err = 1; return NULL; }
            ps->p++;
            JVal *v = jparse_value(ps, depth + 1);
            if (!v) return NULL;
            if (!jobj_push(ps, o, k, v)) return NULL;
            jws(ps);
            if (ps->p < ps->end && *ps->p == ',') { ps->p++; continue; }
            if (ps->p < ps->end && *ps->p == '}') { ps->p++; break; }
            ps->err = 1;
            return NULL;
        }
        return o;
    }
    if (c == '[') {
        JVal *a = jnew(ps, J_ARR);
        if (!a) return NULL;
        ps->p++;
        jws(ps);
        if (ps->p < ps->end && *ps->p == ']') { ps->p++; return a; }
        for (;;) {
            JVal *v = jparse_value(ps, depth + 1);
            if (!v) return NULL;
            if (!jarr_push(ps, a, v)) return NULL;
            jws(ps);
            if (ps->p < ps->end && *ps->p == ',') { ps->p++; continue; }
            if (ps->p < ps->end && *ps->p == ']') { ps->p++; break; }
            ps->err = 1;
            return NULL;
        }
        return a;
    }
    if (c == 't' && ps->end - ps->p >= 4 && !memcmp(ps->p, "true", 4)) {
        ps->p += 4;
        JVal *v = jnew(ps, J_BOOL);
        if (v) v->b = 1;
        return v;
    }
    if (c == 'f' && ps->end - ps->p >= 5 && !memcmp(ps->p, "false", 5)) {
        ps->p += 5;
        JVal *v = jnew(ps, J_BOOL);
        if (v) v->b = 0;
        return v;
    }
    if (c == 'n' && ps->end - ps->p >= 4 && !memcmp(ps->p, "null", 4)) {
        ps->p += 4;
        return jnew(ps, J_NULL);
    }
    if (c == '-' || (c >= '0' && c <= '9')) return jparse_number(ps);

    ps->err = 1;
    return NULL;
}

static JVal *json_parse(const char *src, size_t len, Arena *a) {
    JParser ps;
    ps.p = src;
    ps.end = src + len;
    ps.a = a;
    ps.err = 0;
    ps.depth = 0;

    JVal *v = jparse_value(&ps, 0);
    if (ps.err || !v) return NULL;
    jws(&ps);
    if (ps.p != ps.end) return NULL;
    return v;
}


static JVal *jget(const JVal *o, const char *key) {
    if (!o || o->t != J_OBJ) return NULL;
    size_t kl = strlen(key);
    for (size_t i = 0; i < o->olen; i++) {
        if (o->keys[i] && strlen(o->keys[i]) == kl &&
            !memcmp(o->keys[i], key, kl))
            return o->vals[i];
    }
    return NULL;
}

static double jnum(const JVal *v, double def) {
    return (v && v->t == J_NUM) ? v->num : def;
}

static int jbool(const JVal *v, int def) {
    return (v && v->t == J_BOOL) ? v->b : def;
}

static const char *jstr(const JVal *v, const char *def) {
    return (v && v->t == J_STR) ? v->str : def;
}

/* Cari key di root; untuk model multimodal, prioritaskan text_config. */
static JVal *cfg_find(JVal *root, const char *key) {
    if (!root) return NULL;
    JVal *tc = jget(root, "text_config");
    if (tc && tc->t == J_OBJ) {
        JVal *v = jget(tc, key);
        if (v) return v;
    }
    return jget(root, key);
}

static int cfg_i(JVal *root, const char *key, int def) {
    JVal *v = cfg_find(root, key);
    return (v && v->t == J_NUM) ? (int)v->num : def;
}

static double cfg_f(JVal *root, const char *key, double def) {
    JVal *v = cfg_find(root, key);
    return (v && v->t == J_NUM) ? v->num : def;
}

/* â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
 *  KONFIGURASI MODEL
 * â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â• */
#define MAX_LAYERS 512

typedef struct {
    int   n_layer;
    int   n_embd;
    int   n_head;
    int   n_kv;
    int   head_dim;
    int   global_head_dim;   /* Gemma4: head_dim layer full_attention */
    int   ple_dim;           /* Gemma4: hidden_size_per_layer_input */
    int   n_kv_shared;       /* Gemma4: jumlah layer terakhir berbagi KV */
    int   n_ff;
    int   n_ff_max;          /* maks intermediate antar-layer (double-wide Gemma4) */
    int   n_vocab;
    int   n_ctx;
    int   ctx_max;
    int   sliding_window;
    int   sliding_pattern;
    int   has_layer_types;
    uint8_t layer_local[MAX_LAYERS];
    int   q_dim, kv_dim;
    int   bos;
    int   n_eos;
    int   eos[8];
    float eps;
    float rope_theta;
    float rope_local;
    float rope_factor;   /* faktor linear RoPE global; 1.0 = tanpa skala */
    int   rope_linear;   /* 1 bila config memakai rope_type=linear */
    float rope_partial_full; /* Gemma4: fraksi dimensi dirotasi (full_attention) */
    float attn_scale;
    float embed_scale;
    float attn_softcap;
    float logit_softcap;
    int   attention_bias;
    int   embedding_dim;   /* EmbeddingGemma2: dimensi vektor keluaran */
} Config;

static Config g_cfg;

/* Nama model_type (mis. "gemma4_text") dari metadata .qnm. */
static char g_model_type[64];

/* Model encoder E5 (multilingual-e5-small) dalam format .qnm. */
static int g_e5 = 0;

/* EmbeddingGemma2 (encoder Gemma4): dihitung sebagai keluarga Gemma4. */
static int g_embed_gemma = 0;

/* Llama 3 (text-only): RMSNorm tanpa +1, SwiGLU, 2 norm per layer. */
static int g_llama = 0;

/* Konteks RAG hasil retrieval (--rag-context), disisipkan ke prompt. */
static char *g_rag_context = NULL;

/* Gemma4 (folder nvidia): PLE, KV sharing, head_dim per tipe layer. */
static int g_gemma4 = 0;
static int g_first_shared = 0;      /* indeks layer shared pertama (reuse KV) */
static int g_prod_sliding = -1;     /* layer produsen KV sliding terakhir */
static int g_prod_full = -1;        /* layer produsen KV full terakhir */
static int g_cache_slot[MAX_LAYERS]; /* slot cache KV per layer (-1 = shared) */

static int layer_is_local(int l) {
    if (g_cfg.has_layer_types) return g_cfg.layer_local[l] != 0;
    return g_cfg.sliding_window > 0 &&
           ((l + 1) % g_cfg.sliding_pattern != 0);
}

/* Terapkan satu entri rope_parameters/rope_scaling. */
static void rope_entry_apply(JVal *e, float *theta,
                             float *factor, int *linear) {
    if (!e || e->t != J_OBJ) return;
    JVal *th = jget(e, "rope_theta");
    if (th && th->t == J_NUM && theta) *theta = (float)th->num;

    const char *rt = jstr(jget(e, "rope_type"), jstr(jget(e, "type"), ""));
    double f = jnum(jget(e, "factor"), 1.0);
    if (factor && linear && strcmp(rt, "linear") == 0 && f > 1.0) {
        *linear = 1;
        *factor = (float)f;
    }
}

static void config_load(const char *json, size_t len, int user_ctx) {
    size_t cap = len * 8u + 256u * 1024u;
    if (cap < 1024u * 1024u) cap = 1024u * 1024u;
    Arena ar;
    ar.buf = xmalloc(cap);
    ar.cap = cap;
    ar.used = 0;

    JVal *root = json_parse(json, len, &ar);
    if (!root || root->t != J_OBJ)
        fatal("config.json yang tertanam di .qnm tidak valid");

    memset(&g_cfg, 0, sizeof(g_cfg));
    {
        const char *mt = jstr(cfg_find(root, "model_type"), "");
        g_e5 = (strcmp(mt, "e5-qnm") == 0);
        /* EmbeddingGemma2 satu keluarga dengan Gemma4 (encoder-nya),
         * dihitung dengan jalur layer yang sama + mode embed. */
        g_embed_gemma = (strcmp(mt, "embedding_gemma2_text") == 0);
        g_gemma4 = (strncmp(mt, "gemma4", 6) == 0) || g_embed_gemma;
        g_llama = (strcmp(mt, "llama") == 0 || strcmp(mt, "llama3") == 0);
        snprintf(g_model_type, sizeof(g_model_type), "%s", mt);
        if (!g_e5 && !g_gemma4 && !g_llama)
            fatal("model_type '%s' tidak didukung; runtime ini mendukung "
                  "Gemma4/Nemotron, EmbeddingGemma2, E5, dan Llama 3", mt);
    }
    g_cfg.n_layer = cfg_i(root, "num_hidden_layers", 0);
    g_cfg.n_embd  = cfg_i(root, "hidden_size", 0);
    g_cfg.n_head  = cfg_i(root, "num_attention_heads", 0);
    g_cfg.n_kv    = cfg_i(root, "num_key_value_heads", g_cfg.n_head);
    g_cfg.head_dim = cfg_i(root, "head_dim", 0);
    if (g_cfg.head_dim <= 0 && g_cfg.n_head > 0)
        g_cfg.head_dim = g_cfg.n_embd / g_cfg.n_head;
    g_cfg.global_head_dim = cfg_i(root, "global_head_dim", g_cfg.head_dim);
    if (g_cfg.global_head_dim <= 0) g_cfg.global_head_dim = g_cfg.head_dim;
    g_cfg.n_ff    = cfg_i(root, "intermediate_size", 0);
    g_cfg.n_ff_max = g_cfg.n_ff;
    g_cfg.ple_dim = cfg_i(root, "hidden_size_per_layer_input", 0);
    g_cfg.embedding_dim = cfg_i(root, "embedding_dim", 0);
    g_cfg.n_kv_shared = cfg_i(root, "num_kv_shared_layers", 0);
    g_cfg.n_vocab = cfg_i(root, "vocab_size", 0);
    g_cfg.ctx_max = cfg_i(root, "max_position_embeddings", 32768);
    g_cfg.sliding_window = cfg_i(root, "sliding_window", 0);
    g_cfg.sliding_pattern = cfg_i(root, "sliding_window_pattern", 0);
    g_cfg.eps = (float)cfg_f(root, "rms_norm_eps", 1e-6);
    g_cfg.rope_theta = (float)cfg_f(root, "rope_theta", 1000000.0);
    g_cfg.rope_local = (float)cfg_f(root, "rope_local_base_freq", 10000.0);
    g_cfg.rope_factor = 1.0f;
    g_cfg.rope_linear = 0;
    g_cfg.rope_partial_full = 1.0f;

    /* Gemma-3 memakai rope_parameters per jenis layer; Gemma-2 memakai
     * rope_scaling global. Keduanya didukung di sini. */
    JVal *rp = cfg_find(root, "rope_parameters");
    if (!rp) rp = cfg_find(root, "rope_scaling");
    if (rp && rp->t == J_OBJ) {
        JVal *full = jget(rp, "full_attention");
        JVal *sliding = jget(rp, "sliding_attention");
        if (full || sliding) {
            rope_entry_apply(full, &g_cfg.rope_theta,
                             &g_cfg.rope_factor, &g_cfg.rope_linear);
            rope_entry_apply(sliding, &g_cfg.rope_local, NULL, NULL);
            if (full) {
                JVal *pf = jget(full, "partial_rotary_factor");
                if (pf && pf->t == J_NUM) g_cfg.rope_partial_full = (float)pf->num;
            }
        } else {
            rope_entry_apply(rp, &g_cfg.rope_theta,
                             &g_cfg.rope_factor, &g_cfg.rope_linear);
        }
    }

    /* layer_types (Gemma-3) menentukan sliding vs full per layer. */
    JVal *lt = cfg_find(root, "layer_types");
    if (lt && lt->t == J_ARR && (int)lt->alen >= g_cfg.n_layer) {
        g_cfg.has_layer_types = 1;
        for (int l = 0; l < g_cfg.n_layer; l++) {
            const char *s = jstr(lt->arr[l], "");
            g_cfg.layer_local[l] = strcmp(s, "sliding_attention") == 0;
        }
    }

    double qscalar = cfg_f(root, "query_pre_attn_scalar", g_cfg.head_dim);
    if (qscalar <= 0) qscalar = g_cfg.head_dim;
    g_cfg.attn_scale = (float)(1.0 / sqrt(qscalar));
    if (g_gemma4) g_cfg.attn_scale = 1.0f; /* Gemma4: scaling=1.0, q/k dinorm RMS */
    g_cfg.embed_scale = (g_e5 || g_llama) ? (float)cfg_f(root, "embed_scale", 1.0)
                                          : sqrtf((float)g_cfg.n_embd);
    g_cfg.attn_softcap = (float)cfg_f(root, "attn_logit_softcapping", 0.0);
    g_cfg.logit_softcap = (float)cfg_f(root, "final_logit_softcapping", 0.0);
    g_cfg.attention_bias = jbool(cfg_find(root, "attention_bias"), 0);

    g_cfg.bos = cfg_i(root, "bos_token_id", 2);
    g_cfg.n_eos = 0;
    JVal *eos = cfg_find(root, "eos_token_id");
    if (eos) {
        if (eos->t == J_NUM) {
            g_cfg.eos[g_cfg.n_eos++] = (int)eos->num;
        } else if (eos->t == J_ARR) {
            for (size_t i = 0; i < eos->alen && g_cfg.n_eos < 8; i++) {
                if (eos->arr[i]->t == J_NUM)
                    g_cfg.eos[g_cfg.n_eos++] = (int)eos->arr[i]->num;
            }
        }
    }
    if (g_cfg.n_eos == 0) g_cfg.eos[g_cfg.n_eos++] = 1;

    if (g_cfg.n_layer <= 0 || g_cfg.n_layer > MAX_LAYERS ||
        g_cfg.n_embd <= 0 || g_cfg.n_head <= 0 ||
        g_cfg.head_dim <= 0 || g_cfg.n_ff <= 0 || g_cfg.n_vocab <= 0)
        fatal("config.json tidak lengkap (layer/embd/head/ff/vocab)");
    if (g_cfg.n_kv <= 0 || g_cfg.n_head % g_cfg.n_kv != 0)
        fatal("num_key_value_heads tidak valid");
    if (g_cfg.sliding_pattern <= 0)
        g_cfg.sliding_pattern = g_cfg.n_layer + 1;
    if (g_cfg.attention_bias && !g_e5)
        fatal("attention_bias=true belum didukung (model ini bias=false)");

    if (g_gemma4) {
        g_cfg.q_dim = g_cfg.n_head * g_cfg.global_head_dim;
        g_cfg.kv_dim = g_cfg.n_kv * g_cfg.global_head_dim;
    } else {
        g_cfg.q_dim = g_cfg.n_head * g_cfg.head_dim;
        g_cfg.kv_dim = g_cfg.n_kv * g_cfg.head_dim;
    }
    g_first_shared = g_cfg.n_layer;
    g_prod_sliding = g_prod_full = -1;
    for (int l = 0; l < g_cfg.n_layer; l++) g_cache_slot[l] = l;
    if (g_gemma4 && g_cfg.n_kv_shared > 0) {
        g_first_shared = g_cfg.n_layer - g_cfg.n_kv_shared;
        if (g_first_shared < 0) g_first_shared = 0;
        int slot = 0;
        for (int l = 0; l < g_cfg.n_layer; l++) {
            if (l < g_first_shared) {
                g_cache_slot[l] = slot++;
                if (layer_is_local(l)) g_prod_sliding = l; else g_prod_full = l;
            } else {
                g_cache_slot[l] = -1;
            }
        }
        for (int l = g_first_shared; l < g_cfg.n_layer; l++) {
            if (layer_is_local(l) && g_prod_sliding < 0)
                fatal("tidak ada layer produsen KV sliding untuk layer shared %d", l);
            if (!layer_is_local(l) && g_prod_full < 0)
                fatal("tidak ada layer produsen KV full untuk layer shared %d", l);
        }
    }

    int ctx = user_ctx > 0 ? user_ctx : 4096;
    if (ctx > g_cfg.ctx_max) ctx = g_cfg.ctx_max;
    if (ctx < 64) ctx = 64;
    g_cfg.n_ctx = ctx;

    free(ar.buf);
}

/* â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
 *  TOKENIZER SENTENCEPIECE BPE
 * â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â• */
typedef struct {
    const char *s;
    uint32_t    len;
    float       score;
    uint8_t     type;      /* 1=NORMAL 2=UNKNOWN 3=CONTROL 4=USER 5=UNUSED 6=BYTE */
    uint32_t    id;
} Piece;

static Piece   *g_pieces = NULL;
static int      g_n_pieces = 0;
static const uint8_t *g_tokbuf = NULL;
static size_t   g_tokbuf_n = 0;

static int32_t *g_hash = NULL;
static uint32_t g_hash_mask = 0;

static uint8_t *g_atomic = NULL;      /* 1 = dicocokkan atomik */
static uint8_t *g_is_special = NULL;  /* 1 = special (tidak ditampilkan) */
static uint8_t *g_atomic_len = NULL;  /* panjang yang punya piece atomik */
static size_t   g_atomic_maxlen = 0;
static int      g_space_is_gpt2 = 0;  /* 1 = spasi token U+0120 (?, Llama/GPT-2 BPE) */
static int      g_bos_id = -1;        /* token BOS yang dipakai chat */

static int      g_byte_id[256];
static int      g_unk_id = 3;
static int      g_end_turn_id = 106;
static uint8_t *g_stop_flag = NULL;
static uint8_t *g_disallow = NULL;
static int      g_nl_ids[8];
static int      g_n_nl = 0;

#define SP_PIECE "\xE2\x96\x81"   /* U+2581 â– */
#define SP_PIECE_LEN 3

static uint32_t hash_bytes(const void *p, size_t n) {
    const uint8_t *s = (const uint8_t *)p;
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) {
        h ^= s[i];
        h *= 16777619u;
    }
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    return h;
}

static int find_piece_range(const char *s, uint32_t len) {
    if (!g_hash || g_n_pieces == 0) return -1;
    uint32_t idx = hash_bytes(s, len) & g_hash_mask;
    for (;;) {
        int32_t id = g_hash[idx];
        if (id < 0) return -1;
        Piece *p = &g_pieces[id];
        if (p->len == len && !memcmp(p->s, s, len)) return (int)id;
        idx = (idx + 1) & g_hash_mask;
    }
}

static int pb_varint(const uint8_t **pp, const uint8_t *end, uint64_t *out) {
    const uint8_t *p = *pp;
    uint64_t v = 0;
    int shift = 0;
    while (p < end && shift <= 63) {
        uint8_t c = *p++;
        v |= (uint64_t)(c & 0x7Fu) << shift;
        if (!(c & 0x80u)) {
            *pp = p;
            *out = v;
            return 1;
        }
        shift += 7;
    }
    return 0;
}

static int pb_skip(const uint8_t **pp, const uint8_t *end, int wt) {
    const uint8_t *p = *pp;
    uint64_t x;
    switch (wt) {
        case 0:
            if (!pb_varint(&p, end, &x)) return 0;
            break;
        case 1:
            if (end - p < 8) return 0;
            p += 8;
            break;
        case 2: {
            if (!pb_varint(&p, end, &x)) return 0;
            if ((uint64_t)(end - p) < x) return 0;
            p += (size_t)x;
            break;
        }
        case 5:
            if (end - p < 4) return 0;
            p += 4;
            break;
        default:
            return 0;
    }
    *pp = p;
    return 1;
}

static int pb_get_len(const uint8_t **pp, const uint8_t *end,
                      const uint8_t **data, size_t *len) {
    const uint8_t *p = *pp;
    uint64_t x;
    if (!pb_varint(&p, end, &x)) return 0;
    if ((uint64_t)(end - p) < x) return 0;
    *data = p;
    *len = (size_t)x;
    *pp = p + (size_t)x;
    return 1;
}

static void parse_piece_message(const uint8_t *p, const uint8_t *end,
                                Piece *out) {
    const uint8_t *s = NULL;
    size_t slen = 0;
    uint32_t score_bits = 0;
    uint64_t type = 1;

    while (p < end) {
        uint64_t key;
        if (!pb_varint(&p, end, &key)) break;
        int field = (int)(key >> 3);
        int wt = (int)(key & 7u);

        if (field == 1 && wt == 2) {
            if (!pb_get_len(&p, end, &s, &slen)) break;
        } else if (field == 2 && wt == 5) {
            if (end - p < 4) break;
            memcpy(&score_bits, p, 4);
            p += 4;
        } else if (field == 3 && wt == 0) {
            if (!pb_varint(&p, end, &type)) break;
        } else {
            if (!pb_skip(&p, end, wt)) break;
        }
    }

    out->s = (const char *)s;
    out->len = (uint32_t)slen;
    out->type = (uint8_t)(type > 255 ? 255 : type);
    memcpy(&out->score, &score_bits, 4);
}

static void tok_build_hash(void) {
    uint32_t cap = 1;
    while (cap < (uint32_t)g_n_pieces * 2u) cap <<= 1;
    if (cap < 1024) cap = 1024;
    g_hash = xmalloc((size_t)cap * sizeof(int32_t));
    g_hash_mask = cap - 1;
    for (uint32_t i = 0; i < cap; i++) g_hash[i] = -1;

    for (int i = 0; i < g_n_pieces; i++) {
        Piece *p = &g_pieces[i];
        if (!p->s) continue;
        uint32_t idx = hash_bytes(p->s, p->len) & g_hash_mask;
        while (g_hash[idx] >= 0) idx = (idx + 1) & g_hash_mask;
        g_hash[idx] = i;
    }
}

static void tok_mark_special(int id) {
    if (id >= 0 && id < g_n_pieces) {
        g_is_special[id] = 1;
        g_atomic[id] = 1;
    }
}

static void tok_mark_special_name(const char *name) {
    int id = find_piece_range(name, (uint32_t)strlen(name));
    if (id >= 0) tok_mark_special(id);
}

static void tok_rebuild_atomic_lens(void) {
    free(g_atomic_len);
    g_atomic_len = NULL;
    g_atomic_maxlen = 0;
    for (int i = 0; i < g_n_pieces; i++) {
        if (!g_atomic[i]) continue;
        if (g_pieces[i].len > g_atomic_maxlen)
            g_atomic_maxlen = g_pieces[i].len;
    }
    if (g_atomic_maxlen == 0) return;
    g_atomic_len = xcalloc(g_atomic_maxlen + 1, 1);
    for (int i = 0; i < g_n_pieces; i++) {
        if (!g_atomic[i]) continue;
        size_t l = g_pieces[i].len;
        if (l <= g_atomic_maxlen) g_atomic_len[l] = 1;
    }
}

static void tokenizer_load(const uint8_t *tokmodel, size_t n,
                           const uint8_t *tokcfg, size_t tokcfg_n) {
    g_tokbuf = tokmodel;
    g_tokbuf_n = n;
    g_bos_id = g_cfg.bos;

    const uint8_t *p = g_tokbuf;
    const uint8_t *end = g_tokbuf + n;
    int cap = 1024;

    g_pieces = xmalloc((size_t)cap * sizeof(Piece));
    g_n_pieces = 0;

    while (p < end) {
        uint64_t key;
        if (!pb_varint(&p, end, &key)) break;
        int field = (int)(key >> 3);
        int wt = (int)(key & 7u);

        if (field == 1 && wt == 2) {
            const uint8_t *sub = NULL;
            size_t slen = 0;
            if (!pb_get_len(&p, end, &sub, &slen)) break;
            if (g_n_pieces == cap) {
                cap *= 2;
                g_pieces = xrealloc(g_pieces, (size_t)cap * sizeof(Piece));
            }
            Piece *pc = &g_pieces[g_n_pieces];
            memset(pc, 0, sizeof(*pc));
            parse_piece_message(sub, sub + slen, pc);
            pc->id = (uint32_t)g_n_pieces;
            g_n_pieces++;
        } else {
            if (!pb_skip(&p, end, wt)) break;
        }
    }

    if (g_n_pieces < 256)
        fatal("tokenizer.model tidak valid (hanya %d piece)", g_n_pieces);

    /* Llama 3 / BPE: tokenizer.model bisa hanya berisi 128000 base piece
     * sementara vocab config 128256 (256 special/reserved token). Perluas
     * agar stop/disallow/eos id di rentang tambahan bisa ditandai. */
    int vocab_n = g_cfg.n_vocab > g_n_pieces ? g_cfg.n_vocab : g_n_pieces;
    if (vocab_n > g_n_pieces) {
        g_pieces = xrealloc(g_pieces, (size_t)vocab_n * sizeof(Piece));
        for (int i = g_n_pieces; i < vocab_n; i++) {
            memset(&g_pieces[i], 0, sizeof(Piece));
            g_pieces[i].id = (uint32_t)i;
            g_pieces[i].type = 4; /* USER/special slot kosong */
        }
        g_n_pieces = vocab_n;
    }

    tok_build_hash();

    g_atomic = xcalloc((size_t)g_n_pieces, 1);
    g_is_special = xcalloc((size_t)g_n_pieces, 1);
    for (int i = 0; i < g_n_pieces; i++) {
        uint8_t t = g_pieces[i].type;
        if (t == 2 || t == 3 || t == 4) g_atomic[i] = 1;
    }

    /* Byte fallback: cari <0x00> .. <0xFF>. */
    for (int b = 0; b < 256; b++) {
        char nm[8];
        snprintf(nm, sizeof(nm), "<0x%02X>", b);
        g_byte_id[b] = find_piece_range(nm, 6);
    }
    int unk = find_piece_range("<unk>", 5);
    g_unk_id = unk >= 0 ? unk : 3;

    /* Special token dari tokenizer_config.json (added_tokens_decoder). */
    Arena ar;
    memset(&ar, 0, sizeof(ar));
    JVal *tc = NULL;
    if (tokcfg && tokcfg_n) {
        size_t cap = tokcfg_n * 10u + 2u * 1024u * 1024u;
        ar.buf = xmalloc(cap);
        ar.cap = cap;
        ar.used = 0;
        tc = json_parse((const char *)tokcfg, tokcfg_n, &ar);
    }
    int got_special = 0;
    if (tc) {
        JVal *at = jget(tc, "added_tokens_decoder");
        if (at && at->t == J_OBJ) {
            for (size_t i = 0; i < at->olen; i++) {
                JVal *o = at->vals[i];
                if (!o || o->t != J_OBJ) continue;
                char *e = NULL;
                long id = strtol(at->keys[i], &e, 10);
                if (!(e && *e == 0)) continue;
                int iid = (int)id;
                JVal *sp = jget(o, "special");
                if (sp && sp->t == J_BOOL && sp->b) {
                    tok_mark_special(iid);
                    got_special = 1;
                }
                /* Simpan content ke slot piece jika slot ini kosong (ID tambahan
                 * Llama 3 berada di luar tokenizer.model base vocab). */
                const char *content = jstr(jget(o, "content"), NULL);
                if (content && iid >= 0 && iid < g_n_pieces) {
                    Piece *pc = &g_pieces[iid];
                    if (pc->s == NULL || pc->len == 0) {
                        pc->s = xstrdup(content);
                        pc->len = (uint32_t)strlen(pc->s);
                        pc->type = 3; /* CONTROL */
                    }
                }
            }
        }
    }
    if (!got_special) {
        /* Cadangan bila tokenizer_config.json tidak ada. */
        static const char *names[] = {
            "<pad>", "<eos>", "<bos>", "<unk>", "<mask>",
            "<start_of_turn>", "<end_of_turn>", "[multimodal]",
            "<start_of_image>", "<end_of_image>", "<image_soft_token>",
            NULL
        };
        for (int i = 0; names[i]; i++) tok_mark_special_name(names[i]);
        for (int i = 0; i < g_n_pieces; i++) {
            Piece *pc = &g_pieces[i];
            if (pc->len >= 8 && !memcmp(pc->s, "<unused", 7))
                tok_mark_special(i);
        }
    }

    free(ar.buf);
    /* Rebuild hash agar token tambahan (added_tokens_decoder) bisa dicari
     * by-string (stop/disallow/EOT detection). */
    tok_build_hash();
    tok_rebuild_atomic_lens();

    free(g_stop_flag);
    free(g_disallow);
    g_stop_flag = xcalloc((size_t)g_n_pieces, 1);
    g_disallow = xcalloc((size_t)g_n_pieces, 1);

    for (int i = 0; i < g_cfg.n_eos; i++) {
        int id = g_cfg.eos[i];
        if (id >= 0 && id < g_n_pieces) g_stop_flag[id] = 1;
    }
    int et = find_piece_range("<end_of_turn>", 13);
    if (et >= 0) {
        g_end_turn_id = et;
        g_stop_flag[et] = 1;
    }
    if (g_gemma4) {
        int tt = find_piece_range("<turn|>", 7);
        if (tt >= 0) g_stop_flag[tt] = 1;
    }
    if (g_llama) {
        int eot = find_piece_range("<|eot_id|>", 10);
        if (eot >= 0) { g_stop_flag[eot] = 1; g_is_special[eot] = 1; }
        int eoh = find_piece_range("<|end_of_text|>", 15);
        if (eoh >= 0) { g_stop_flag[eoh] = 1; g_is_special[eoh] = 1; }
        int soh = find_piece_range("<|start_header_id|>", 19);
        if (soh >= 0) { g_disallow[soh] = 1; g_is_special[soh] = 1; g_atomic[soh] = 1; }
        int eh = find_piece_range("<|end_header_id|>", 17);
        if (eh >= 0) { g_disallow[eh] = 1; g_is_special[eh] = 1; g_atomic[eh] = 1; }
        int bot = find_piece_range("<|begin_of_text|>", 17);
        if (bot >= 0) { g_is_special[bot] = 1; g_atomic[bot] = 1; if (g_bos_id < 0) g_bos_id = bot; }
        /* Tandai semua token reserved/special Llama <|...|> sebagai special. */
        for (int i = 0; i < g_n_pieces; i++) {
            Piece *pc = &g_pieces[i];
            if (pc->len >= 4 && pc->s && pc->s[0] == '<' && pc->s[1] == '|' &&
                pc->s[pc->len - 2] == '|' && pc->s[pc->len - 1] == '>') {
                g_is_special[i] = 1;
                g_atomic[i] = 1;
                if (!g_stop_flag[i]) g_disallow[i] = 1;
            }
        }
        /* Tapi EOT/End-of-text tetap stop (boleh dipilih sampler lalu stop). */
        if (eot >= 0) { g_stop_flag[eot] = 1; g_disallow[eot] = 0; }
        if (eoh >= 0) { g_stop_flag[eoh] = 1; g_disallow[eoh] = 0; }
    }

    for (int i = 0; i < g_n_pieces; i++) {
        if (g_is_special[i] && !g_stop_flag[i]) g_disallow[i] = 1;
        Piece *pc = &g_pieces[i];
        if (pc->len >= 8 && !memcmp(pc->s, "<unused", 7)) g_disallow[i] = 1;
        if (pc->len == 6 && !memcmp(pc->s, "<mask>", 6)) g_disallow[i] = 1;
        if (pc->len == 12 && !memcmp(pc->s, "[multimodal]", 12)) g_disallow[i] = 1;
        /* Llama 3: jangan pernah memancarkan token header/special kontrol. */
        if (g_llama && pc->len >= 2 && pc->s[0] == '<' && pc->s[1] == '|'
            && !g_stop_flag[i]) g_disallow[i] = 1;
    }

        /* Deteksi marker spasi tokenizer: SentencePiece pakai U+2581 (?),
     * sedangkan BPE/GPT-2/Llama pakai U+0120 (?). */
    g_space_is_gpt2 = 0;
    {
        int sp = find_piece_range("\xE2\x96\x81", 3);
        int gp = find_piece_range("\xC4\xA0", 2);
        /* Heuristik: bila ada piece ? (atau awalan ? lazim) dan bukan SentencePiece murni. */
        if (gp >= 0 && sp < 0) g_space_is_gpt2 = 1;
        else if (g_llama) g_space_is_gpt2 = 1;
    }

    /* Pastikan BOS Llama diketahui. */
    if (g_llama && g_bos_id < 0) {
        int b = find_piece_range("<|begin_of_text|>", 17);
        if (b >= 0) g_bos_id = b;
    }

    /* Token newline untuk menutup giliran asisten: "\n" -> biasanya [107]. */
    g_n_nl = 0;
    {
        IdVec tmp;
        idvec_init(&tmp);
        extern void tokenize_text(const char *, size_t, IdVec *);
        tokenize_text("\n", 1, &tmp);
        for (size_t i = 0; i < tmp.n && g_n_nl < 8; i++)
            g_nl_ids[g_n_nl++] = tmp.v[i];
        idvec_free(&tmp);
    }
}

static size_t utf8_char_len(const uint8_t *s, size_t n) {
    if (n == 0) return 0;
    uint8_t c = s[0];
    size_t l = 1;
    if ((c & 0x80u) == 0) l = 1;
    else if ((c & 0xE0u) == 0xC0u) l = 2;
    else if ((c & 0xF0u) == 0xE0u) l = 3;
    else if ((c & 0xF8u) == 0xF0u) l = 4;
    else l = 1;
    if (l > n) l = 1;
    return l;
}

typedef struct { uint32_t start, len; } Sym;

static void bpe_encode_run(const uint8_t *s, size_t n, IdVec *out) {
    if (n == 0) return;
    Sym *sym = xmalloc(n * sizeof(Sym));
    size_t ns = 0;
    size_t i = 0;

    while (i < n) {
        size_t l = utf8_char_len(s + i, n - i);
        if (l == 0) l = 1;
        sym[ns].start = (uint32_t)i;
        sym[ns].len = (uint32_t)l;
        ns++;
        i += l;
    }

    while (ns > 1) {
        int best = -1;
        float best_score = -INFINITY;

        for (size_t k = 0; k + 1 < ns; k++) {
            size_t total = (size_t)sym[k].len + sym[k + 1].len;
            int id = find_piece_range((const char *)s + sym[k].start,
                                      (uint32_t)total);
            if (id < 0) continue;
            float score = g_pieces[id].score;
            if (best < 0 || score > best_score) {
                best = (int)k;
                best_score = score;
            }
        }
        if (best < 0) break;

        sym[best].len += sym[best + 1].len;
        memmove(&sym[best + 1], &sym[best + 2],
                (ns - (size_t)best - 2) * sizeof(Sym));
        ns--;
    }

    for (size_t k = 0; k < ns; k++) {
        int id = find_piece_range((const char *)s + sym[k].start, sym[k].len);
        if (id >= 0) {
            idvec_push(out, id);
            continue;
        }
        for (uint32_t j = 0; j < sym[k].len; j++) {
            uint8_t b = s[sym[k].start + j];
            idvec_push(out, g_byte_id[b] >= 0 ? g_byte_id[b] : g_unk_id);
        }
    }
    free(sym);
}

void tokenize_text(const char *text, size_t len, IdVec *out) {
    /* Normalisasi spasi: SentencePiece (Gemma) pakai U+2581 (?),
     * BPE GPT-2/Llama pakai U+0120 (?). */
    size_t cap = len * 3 + 1;
    uint8_t *norm = xmalloc(cap);
    size_t nn = 0;
    for (size_t i = 0; i < len; i++) {
        if ((unsigned char)text[i] == ' ') {
            if (g_space_is_gpt2) {
                norm[nn++] = 0xC4;
                norm[nn++] = 0xA0; /* U+0120 ? */
            } else {
                norm[nn++] = 0xE2;
                norm[nn++] = 0x96;
                norm[nn++] = 0x81; /* U+2581 ? */
            }
        } else {
            norm[nn++] = (uint8_t)text[i];
        }
    }

    uint8_t *run = xmalloc(nn + 1);
    size_t rn = 0;
    size_t i = 0;

    while (i < nn) {
        int match = -1;
        size_t mlen = 0;
        size_t maxl = nn - i;
        if (g_atomic_maxlen > 0 && maxl > g_atomic_maxlen)
            maxl = g_atomic_maxlen;

        for (size_t l = maxl; l >= 1; l--) {
            if (!g_atomic_len || !g_atomic_len[l]) continue;
            int id = find_piece_range((const char *)norm + i, (uint32_t)l);
            if (id >= 0 && g_atomic[id]) {
                match = id;
                mlen = l;
                break;
            }
        }

        if (match >= 0) {
            if (rn) {
                bpe_encode_run(run, rn, out);
                rn = 0;
            }
            idvec_push(out, match);
            i += mlen;
        } else {
            run[rn++] = norm[i++];
        }
    }
    if (rn) bpe_encode_run(run, rn, out);

    free(run);
    free(norm);
}

/* Normalisasi digit subscript/superscript ke ASCII. Model Gemma sering
 * menulis H₂O; byte UTF-8-nya (E2 82 82) tampil sebagai "Γéé" bila konsol
 * memakai CP437. Mengubahnya ke "2" membuat output aman di console mana pun.
 * Mengembalikan 1 + panjang byte yang dikonsumsi lewat *used. */
static int ascii_digit_from_utf8(const char *s, uint32_t len, uint32_t i,
                                 char *out, uint32_t *used) {
    const unsigned char *b = (const unsigned char *)s;
    if (i + 2 < len && b[i] == 0xE2 && b[i + 1] == 0x82 &&
        b[i + 2] >= 0x80 && b[i + 2] <= 0x89) {          /* U+2080..2089 */
        *out = (char)('0' + (b[i + 2] - 0x80)); *used = 3; return 1;
    }
    if (i + 2 < len && b[i] == 0xE2 && b[i + 1] == 0x80 &&
        b[i + 2] == 0xB0) {                               /* U+2070 */
        *out = '0'; *used = 3; return 1;
    }
    if (i + 2 < len && b[i] == 0xE2 && b[i + 1] == 0x81 &&
        b[i + 2] >= 0xB4 && b[i + 2] <= 0xB9) {           /* U+2074..2079 */
        *out = (char)('0' + (b[i + 2] - 0xB4 + 4)); *used = 3; return 1;
    }
    if (i + 1 < len && b[i] == 0xC2 &&
        (b[i + 1] == 0xB2 || b[i + 1] == 0xB3 ||
         b[i + 1] == 0xB9)) {                             /* U+00B2/B3/B9 */
        *out = b[i + 1] == 0xB2 ? '2' :
               b[i + 1] == 0xB3 ? '3' : '9';
        *used = 2; return 1;
    }
    if (i + 2 < len && b[i] == 0xE2 && b[i + 1] == 0x96 &&
        b[i + 2] == 0x81) {                               /* U+2581 -> spasi */
        *out = ' '; *used = 3; return 1;
    }
    if (i + 1 < len && b[i] == 0xC4 && b[i + 1] == 0xA0) { /* U+0120 ? -> spasi */
        *out = ' '; *used = 2; return 1;
    }
    return 0;
}

static void print_token(int id) {
    if (id < 0 || id >= g_n_pieces) return;
    if (g_is_special[id]) return;
    Piece *p = &g_pieces[id];

    if (p->type == 6) {
        if (p->len == 6 && p->s[0] == '<' && p->s[1] == '0' &&
            p->s[2] == 'x' && p->s[5] == '>') {
            int hi = hexval((unsigned char)p->s[3]);
            int lo = hexval((unsigned char)p->s[4]);
            if (hi >= 0 && lo >= 0) {
                unsigned char b = (unsigned char)((hi << 4) | lo);
                emit_token_bytes((const char *)&b, 1);
            }
        }
        return;
    }

    /* Kumpulkan satu token dulu supaya C# menerima satu panggilan per token,
     * bukan satu panggilan per byte. */
    char buf[1024];
    size_t n = 0;
    for (uint32_t i = 0; i < p->len; ) {
        /* Decode satu codepoint UTF-8 dari piece. */
        size_t used = 0;
        uint32_t cp = utf8_decode_one(p->s + i, p->len - i, &used);
        if (used == 0) used = 1;

        /* Llama/GPT-2 BPE: spasi adalah U+0120 (?). */
        if (g_space_is_gpt2 && cp == 0x0120) {
            if (n + 1 >= sizeof(buf)) { emit_token_bytes(buf, n); n = 0; }
            buf[n++] = ' ';
            i += (uint32_t)used;
            continue;
        }

        /* Llama/GPT-2 BPE: byte-level unicode mapping -> byte asli.
         * Ini memperbaiki karakter non-ASCII (UTF-8) seperti "?" yang
         * di-tokenize sebagai byte Latin-1 lalu dipetakan ke codepoint
         * GPT-2 (mis. 0xC3 -> U+00C3, 0xA9 -> U+00A9) sehingga saat
         * decode harus kembali jadi byte 0xC3 0xA9, bukan UTF-8 dari
         * codepoint U+00C3/U+00A9. */
        if (g_space_is_gpt2) {
            unsigned char ob = 0;
            if (gpt2_cp_to_byte(cp, &ob)) {
                if (n + 1 >= sizeof(buf)) { emit_token_bytes(buf, n); n = 0; }
                buf[n++] = (char)ob;
                i += (uint32_t)used;
                continue;
            }
        }

        /* Gemma SentencePiece: U+2581 -> spasi. */
        char norm;
        uint32_t used_norm = 0;
        if (ascii_digit_from_utf8(p->s, p->len, i, &norm, &used_norm)) {
            if (n + 1 >= sizeof(buf)) { emit_token_bytes(buf, n); n = 0; }
            buf[n++] = norm;
            i += used_norm;
            continue;
        }

        /* Default: salin byte UTF-8 asli dari piece. */
        for (size_t k = 0; k < used && i + k < p->len; k++) {
            if (n + 1 >= sizeof(buf)) { emit_token_bytes(buf, n); n = 0; }
            buf[n++] = p->s[i + k];
        }
        i += (uint32_t)used;
    }
    if (n) emit_token_bytes(buf, n);
}

/* â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
 *  BERKAS .QNM (QNM1): METADATA + INDEX + PAYLOAD
 * â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â• */
#define DR9_CHUNK_ELEMS 4000000u

typedef enum {
    T_QNM = 0,      /* q4m / qnm: blok 32, skala f16 + kode terkemas */
    T_SPLIT4,       /* fp16-split4: 4 aliran nibble FP16 */
    T_RAW,          /* tensor non-float apa adanya */
    T_DR9,          /* q4m-dr9 / qnm-dr9: {3,6} -> INT2, lainnya -> INT4/QnM */
    T_FP8_SPLIT2,    /* fp8-split2: 2 aliran nibble INT8 + skala f16 per blok */
    T_FP4_SPLIT2    /* fp4-split2: INT4 (2 nilai per U8, bias+8) + skala f16 per blok */
} TensorMode;

typedef struct {
    uint64_t elem_start;
    uint32_t elem_count;
    uint32_t n2, n4;
    uint64_t mask_off;
    uint64_t q2_off;
    uint64_t q4_off;
} Dr9Chunk;

typedef struct {
    char     name[256];
    char     dtype[16];
    int      ndim;
    uint64_t dim[MAX_DIM];
    uint64_t off;          /* offset absolut dari awal berkas/container */
    const uint8_t *base;   /* alamat mmap container asal tensor ini */
    uint64_t bytes;
    uint64_t n_elems;
    uint64_t nblok;
    uint64_t n_pad;
    TensorMode mode;
    int      bits, blok, block_bytes;
    int      bits_36, block_bytes_36;
    Dr9Chunk *dr9_chunks;
    int       n_dr9_chunks;
    uint32_t *dr9_row_c0;
    uint32_t *dr9_row_q2;
    uint32_t  dr9_nrows;
} Tensor;

static Tensor g_tensors[MAX_TENSORS];
static int    g_ntensors = 0;

typedef struct {
    qnm_mmap_t mm;
    const uint8_t *base;
    size_t      size;
    uint64_t    data_start;
    const uint8_t *config;
    size_t      config_n;
    const uint8_t *tok_model;
    size_t      tok_n;
    const uint8_t *tok_cfg;
    size_t      tokcfg_n;
} Model;

static Model g_model;

/* State bersama untuk pelatih/evaluator yang menyertakan berkas ini. */
static float  *g_hidden_dump = NULL;
static Tensor *g_embed = NULL;
static Tensor *g_lm_head = NULL;

static uint64_t tensor_nelem(const Tensor *t) {
    return t->n_elems;
}

static const uint8_t *tensor_data(const Tensor *t) {
    return t->base + t->off;
}

static int dtype_size(const char *d) {
    if (!strcmp(d, "F32")) return 4;
    if (!strcmp(d, "F16") || !strcmp(d, "BF16")) return 2;
    if (!strcmp(d, "U8") || !strcmp(d, "I8") || !strcmp(d, "BOOL")) return 1;
    if (!strcmp(d, "F64")) return 8;
    if (!strcmp(d, "I16")) return 2;
    if (!strcmp(d, "I32")) return 4;
    if (!strcmp(d, "I64")) return 8;
    return 0;
}

static uint32_t rd_u32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static uint64_t rd_u64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

static Tensor *find_tensor(const char *name) {
    for (int i = 0; i < g_ntensors; i++)
        if (!strcmp(g_tensors[i].name, name)) return &g_tensors[i];
    return NULL;
}

static Tensor *require_tensor(const char *name) {
    Tensor *t = find_tensor(name);
    if (!t) fatal("tensor '%s' tidak ditemukan di .qnm", name);
    return t;
}

/* Metadata TLV: [n_files u32] lalu n x [nama u64][nama][data u64][data]. */
static void qnm_metadata_parse(const uint8_t *p, size_t n) {
    if (n < 4) fatal("metadata .qnm tidak lengkap");
    uint32_t nf = rd_u32(p);
    size_t off = 4;

    for (uint32_t i = 0; i < nf; i++) {
        if (off + 8 > n) fatal("metadata .qnm terpotong (nama)");
        uint64_t nl = rd_u64(p + off);
        off += 8;
        if (nl > n - off) fatal("metadata .qnm terpotong (nama)");
        const char *name = (const char *)(p + off);
        off += (size_t)nl;

        if (off + 8 > n) fatal("metadata .qnm terpotong (data)");
        uint64_t dl = rd_u64(p + off);
        off += 8;
        if (dl > n - off) fatal("metadata .qnm terpotong (data)");
        const uint8_t *data = p + off;
        off += (size_t)dl;

        if (nl == 11 && !memcmp(name, "config.json", 11)) {
            g_model.config = data;
            g_model.config_n = (size_t)dl;
        } else if (nl == 15 && !memcmp(name, "tokenizer.model", 15)) {
            g_model.tok_model = data;
            g_model.tok_n = (size_t)dl;
        } else if (nl == 21 && !memcmp(name, "tokenizer_config.json", 21)) {
            g_model.tok_cfg = data;
            g_model.tokcfg_n = (size_t)dl;
        }
    }
}

static void model_load(const char *path) {
    memset(&g_model, 0, sizeof(g_model));
    g_ntensors = 0;
    g_model.mm = qnm_mmap_buka(path);
    if (!g_model.mm.ok) fatal("gagal mmap '%s'", path);
    g_model.base = qnm_mmap_data(&g_model.mm);
    g_model.size = g_model.mm.size;

    if (g_model.size < 20) fatal("berkas .qnm terlalu kecil");
    if (memcmp(g_model.base, "QNM1", 4) != 0)
        fatal("'%s' bukan berkas .qnm (magic bukan QNM1)", path);

    uint64_t meta_len = rd_u64(g_model.base + 4);
    if (meta_len > g_model.size - 12)
        fatal("metadata .qnm melewati akhir berkas");
    qnm_metadata_parse(g_model.base + 12, (size_t)meta_len);

    size_t off = 12 + (size_t)meta_len;
    if (off + 8 > g_model.size) fatal("index .qnm terpotong");
    uint64_t index_len = rd_u64(g_model.base + off);
    off += 8;
    if (index_len > g_model.size - off)
        fatal("index .qnm melewati akhir berkas");
    const char *index_json = (const char *)(g_model.base + off);
    g_model.data_start = off + index_len;

    if (!g_model.config || g_model.config_n == 0)
        fatal("config.json tidak tertanam di .qnm");
    if (!g_model.tok_model || g_model.tok_n == 0)
        fatal("tokenizer.model tidak tertanam di .qnm");

    Arena ar;
    /* Arena JSON index: tiap nilai/struktur menempati beberapa kali
     * ukuran teksnya (JVal 88 byte + string + array tumbuh). Faktor 16
     * memastikan index besar (mis. 719 tensor Gemma4 E4B, ±190 KB)
     * muat; faktor lama 4x habis di tengah parse dan parser gagal. */
    size_t cap = (size_t)index_len * 16u + 2u * 1024u * 1024u;
    ar.buf = xmalloc(cap);
    ar.cap = cap;
    ar.used = 0;
    JVal *root = json_parse(index_json, (size_t)index_len, &ar);
    if (!root || root->t != J_OBJ) fatal("index JSON .qnm tidak valid");

    int index_bits = (int)jnum(jget(root, "bits"), 4);
    int index_blok = (int)jnum(jget(root, "block"), 32);
    int index_blkb = (int)jnum(jget(root, "block_bytes"), 18);

    JVal *arr = jget(root, "tensors");
    if (!arr || arr->t != J_ARR) fatal("index .qnm tidak punya daftar tensor");

    for (size_t i = 0; i < arr->alen; i++) {
        JVal *e = arr->arr[i];
        if (!e || e->t != J_OBJ) continue;
        if (g_ntensors >= MAX_TENSORS)
            fatal("terlalu banyak tensor (maks %d)", MAX_TENSORS);

        Tensor *t = &g_tensors[g_ntensors];
        memset(t, 0, sizeof(*t));

        const char *name = jstr(jget(e, "name"), NULL);
        if (!name) fatal("entri tensor .qnm tanpa nama");
        snprintf(t->name, sizeof(t->name), "%s", name);
        snprintf(t->dtype, sizeof(t->dtype), "%s",
                 jstr(jget(e, "dtype"), "U8"));

        JVal *sh = jget(e, "shape");
        if (sh && sh->t == J_ARR) {
            t->ndim = (int)sh->alen;
            if (t->ndim > MAX_DIM)
                fatal("dimensi tensor '%s' terlalu besar", name);
            for (int j = 0; j < t->ndim; j++)
                t->dim[j] = (uint64_t)jnum(sh->arr[j], 0);
        }

        t->base = g_model.base;
        t->off = g_model.data_start +
                 (uint64_t)jnum(jget(e, "offset"), 0);
        t->bytes = (uint64_t)jnum(jget(e, "bytes"), 0);
        t->n_elems = (uint64_t)jnum(jget(e, "n_elems"), 0);
        if (t->off < g_model.data_start ||
            t->bytes > g_model.size - t->off)
            fatal("tensor '%s' melewati akhir berkas .qnm", name);

        const char *mode = jstr(jget(e, "mode"), "");
        if (!strcmp(mode, "q4m") || !strcmp(mode, "qnm")) {
            t->mode = T_QNM;
            t->bits = (int)jnum(jget(e, "bits"), index_bits);
            t->blok = (int)jnum(jget(e, "block"), index_blok);
            t->block_bytes = (int)jnum(jget(e, "block_bytes"), index_blkb);
            if (t->bits < 1 || t->bits > 16 || t->blok < 8 || t->blok > 64)
                fatal("parameter QnM '%s' tidak didukung (bits=%d blok=%d)",
                      name, t->bits, t->blok);
            uint64_t expect_blocks =
                (t->n_elems + (uint64_t)t->blok - 1) / (uint64_t)t->blok;
            t->nblok = (uint64_t)jnum(jget(e, "blocks"), expect_blocks);
            if (t->nblok != expect_blocks ||
                t->bytes != t->nblok * (uint64_t)t->block_bytes)
                fatal("ukuran QnM '%s' tidak cocok (bytes=%llu, blok=%llu)",
                      name, (unsigned long long)t->bytes,
                      (unsigned long long)t->nblok);
        } else if (!strcmp(mode, "fp16-split4")) {
            t->mode = T_SPLIT4;
            t->n_pad = (uint64_t)jnum(jget(e, "n_pad"),
                                      t->n_elems + (t->n_elems & 1u));
            if (t->n_pad < t->n_elems || (t->n_pad & 1u))
                fatal("n_pad '%s' tidak valid", name);
            if (t->bytes != t->n_pad * 2u)
                fatal("ukuran fp16-split4 '%s' tidak cocok", name);
        } else if (!strcmp(mode, "fp8-split2")) {
            t->mode = T_FP8_SPLIT2;
            t->blok = (int)jnum(jget(e, "block"), index_blok);
            if (t->blok < 2 || (t->blok & 1))
                fatal("block fp8-split2 '%s' tidak valid (block=%d)", name, t->blok);
            uint64_t def_pad = ((t->n_elems + (uint64_t)t->blok - 1) / (uint64_t)t->blok)
                             * (uint64_t)t->blok;
            t->n_pad = (uint64_t)jnum(jget(e, "n_pad"), (double)def_pad);
            if (t->n_pad < t->n_elems || (t->n_pad & 1u) ||
                (t->n_pad % (uint64_t)t->blok) != 0)
                fatal("n_pad fp8-split2 '%s' tidak valid", name);
            uint64_t expect_blocks = t->n_pad / (uint64_t)t->blok;
            t->nblok = (uint64_t)jnum(jget(e, "blocks"), (double)expect_blocks);
            if (t->nblok != expect_blocks ||
                t->bytes != t->n_pad + t->nblok * 2u)
                fatal("ukuran fp8-split2 '%s' tidak cocok (bytes=%llu, n_pad=%llu, blok=%llu)",
                      name, (unsigned long long)t->bytes,
                      (unsigned long long)t->n_pad,
                      (unsigned long long)t->nblok);
        } else if (!strcmp(mode, "fp4-split2")) {
            t->mode = T_FP4_SPLIT2;
            t->blok = (int)jnum(jget(e, "block"), index_blok);
            if (t->blok < 2 || (t->blok & 1))
                fatal("block fp4-split2 '%s' tidak valid (block=%d)", name, t->blok);
            uint64_t def_pad = ((t->n_elems + (uint64_t)t->blok - 1) / (uint64_t)t->blok)
                             * (uint64_t)t->blok;
            t->n_pad = (uint64_t)jnum(jget(e, "n_pad"), (double)def_pad);
            if (t->n_pad < t->n_elems || (t->n_pad & 1u) ||
                (t->n_pad % (uint64_t)t->blok) != 0)
                fatal("n_pad fp4-split2 '%s' tidak valid", name);
            uint64_t expect_blocks = t->n_pad / (uint64_t)t->blok;
            t->nblok = (uint64_t)jnum(jget(e, "blocks"), (double)expect_blocks);
            if (t->nblok != expect_blocks ||
                t->bytes != t->n_pad / 2u + t->nblok * 2u)
                fatal("ukuran fp4-split2 '%s' tidak cocok (bytes=%llu, n_pad=%llu, blok=%llu)",
                      name, (unsigned long long)t->bytes,
                      (unsigned long long)t->n_pad,
                      (unsigned long long)t->nblok);
        } else if (!strcmp(mode, "q4m-dr9") || !strcmp(mode, "qnm-dr9")) {
            t->mode = T_DR9;
            t->bits = (int)jnum(jget(e, "bits"), index_bits);
            t->bits_36 = (int)jnum(jget(e, "bits_filter_36"), 2);
            t->blok = (int)jnum(jget(e, "block"), index_blok);
            int d2 = (t->blok * t->bits_36 + 7) / 8;
            int d4 = (t->blok * t->bits + 7) / 8;
            t->block_bytes_36 = 2 + d2;
            t->block_bytes = 2 + d4;
            if (t->bits < 1 || t->bits > 16 || t->bits_36 != 2 ||
                (t->blok != 32 && t->blok != 8))
                fatal("parameter DR9 '%s' tidak didukung (bits=%d/%d blok=%d)",
                      name, t->bits_36, t->bits, t->blok);

            int nc = t->n_elems == 0 ? 0
                   : (int)((t->n_elems + DR9_CHUNK_ELEMS - 1) / DR9_CHUNK_ELEMS);
            t->dr9_chunks = nc ? xcalloc((size_t)nc, sizeof(Dr9Chunk)) : NULL;
            t->n_dr9_chunks = nc;

            const uint8_t *td = tensor_data(t);
            uint64_t pos_el = 0;
            uint64_t off_b = 0;
            for (int k = 0; k < nc; k++) {
                uint64_t rem = t->n_elems - pos_el;
                uint32_t take = rem > DR9_CHUNK_ELEMS ? DR9_CHUNK_ELEMS : (uint32_t)rem;
                if (off_b + 8 > t->bytes)
                    fatal("DR9 '%s' terpotong di header chunk %d", name, k);
                uint32_t n2 = rd_u32(td + off_b);
                uint32_t n4 = rd_u32(td + off_b + 4);
                if ((uint64_t)n2 + (uint64_t)n4 != take)
                    fatal("DR9 '%s' n2+n4 (%u+%u) != %u", name, n2, n4, take);
                uint64_t mask_off = off_b + 8;
                uint64_t mask_len = (take + 7u) / 8u;
                uint64_t nb2 = n2 ? ((uint64_t)n2 + (uint64_t)t->blok - 1) / (uint64_t)t->blok : 0;
                uint64_t len2 = nb2 * (uint64_t)t->block_bytes_36;
                uint64_t q2_off = mask_off + mask_len;
                uint64_t nb4 = n4 ? ((uint64_t)n4 + (uint64_t)t->blok - 1) / (uint64_t)t->blok : 0;
                uint64_t len4 = nb4 * (uint64_t)t->block_bytes;
                uint64_t q4_off = q2_off + len2;
                if (q4_off + len4 > t->bytes)
                    fatal("DR9 '%s' melewati batas tensor di chunk %d", name, k);
                t->dr9_chunks[k].elem_start = pos_el;
                t->dr9_chunks[k].elem_count = take;
                t->dr9_chunks[k].n2 = n2;
                t->dr9_chunks[k].n4 = n4;
                t->dr9_chunks[k].mask_off = mask_off;
                t->dr9_chunks[k].q2_off = q2_off;
                t->dr9_chunks[k].q4_off = q4_off;
                pos_el += take;
                off_b = q4_off + len4;
            }
            if (off_b != t->bytes)
                fatal("DR9 '%s' ukuran payload tidak cocok (%llu != %llu)",
                      name, (unsigned long long)off_b, (unsigned long long)t->bytes);

            if (t->ndim == 2 && t->dim[0] > 0 && t->dim[1] > 0) {
                uint32_t nrows = (uint32_t)t->dim[0];
                uint32_t ncol = (uint32_t)t->dim[1];
                t->dr9_nrows = nrows;
                t->dr9_row_c0 = xmalloc((size_t)nrows * sizeof(uint32_t));
                t->dr9_row_q2 = xmalloc((size_t)nrows * sizeof(uint32_t));

                uint32_t cur_c = 0;
                uint32_t cur_q2 = 0;
                uint32_t prev_in_c = 0;
                for (uint32_t r = 0; r < nrows; r++) {
                    uint64_t e0 = (uint64_t)r * (uint64_t)ncol;
                    while (cur_c + 1 < (uint32_t)nc &&
                           e0 >= t->dr9_chunks[cur_c].elem_start + t->dr9_chunks[cur_c].elem_count) {
                        cur_c++;
                        cur_q2 = 0;
                        prev_in_c = 0;
                    }
                    uint32_t in_c = (uint32_t)(e0 - t->dr9_chunks[cur_c].elem_start);
                    const uint8_t *mp = td + t->dr9_chunks[cur_c].mask_off;
                    uint32_t idx = prev_in_c;
                    while (idx < in_c && (idx & 7u)) {
                        cur_q2 += (mp[idx >> 3] >> (idx & 7u)) & 1u;
                        idx++;
                    }
                    while (idx + 64u <= in_c) {
                        uint64_t w64;
                        memcpy(&w64, mp + (idx >> 3), 8);
                        w64 = w64 - ((w64 >> 1) & 0x5555555555555555ULL);
                        w64 = (w64 & 0x3333333333333333ULL) + ((w64 >> 2) & 0x3333333333333333ULL);
                        w64 = (w64 + (w64 >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
                        cur_q2 += (uint32_t)((w64 * 0x0101010101010101ULL) >> 56);
                        idx += 64u;
                    }
                    while (idx + 8u <= in_c) {
                        uint8_t b = mp[idx >> 3];
                        b = (uint8_t)(b - ((b >> 1) & 0x55u));
                        b = (uint8_t)((b & 0x33u) + ((b >> 2) & 0x33u));
                        cur_q2 += (uint32_t)((b + (b >> 4)) & 0x0Fu);
                        idx += 8u;
                    }
                    while (idx < in_c) {
                        cur_q2 += (mp[idx >> 3] >> (idx & 7u)) & 1u;
                        idx++;
                    }
                    t->dr9_row_c0[r] = cur_c;
                    t->dr9_row_q2[r] = cur_q2;
                    prev_in_c = in_c;
                }
            }
        } else if (!strcmp(mode, "raw")) {
            t->mode = T_RAW;
            if (t->n_elems == 0 && t->ndim > 0) {
                t->n_elems = 1;
                for (int j = 0; j < t->ndim; j++) t->n_elems *= t->dim[j];
            }
        } else {
            fatal("mode tensor '%s' tidak didukung: '%s'", name, mode);
        }

        g_ntensors++;
    }

    if (getenv("QNM_CHAT_VERBOSE"))
        fprintf(stderr, "[model] %d tensor, payload mulai %llu\n",
                g_ntensors, (unsigned long long)g_model.data_start);

    free(ar.buf);
}

/* â”€â”€ dequant â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */
static void dequant_generic(const uint8_t *p, size_t nblok, int bits,
                            int blok, int block_bytes, float *out) {
    uint32_t max_neg = 1u << (bits - 1);
    uint32_t mask = (bits >= 32) ? 0xFFFFFFFFu : ((1u << bits) - 1u);

    for (size_t b = 0; b < nblok; b++) {
        const uint8_t *bp = p + b * (size_t)block_bytes;
        float s = qnm_f16_to_f32((uint16_t)(bp[0] | ((uint16_t)bp[1] << 8)));
        const uint8_t *q = bp + 2;
        uint64_t acc = 0;
        int nbit = 0;

        for (int i = 0; i < blok; i++) {
            while (nbit < bits) {
                acc |= (uint64_t)(*q++) << nbit;
                nbit += 8;
            }
            uint32_t code = (uint32_t)(acc & mask);
            acc >>= bits;
            nbit -= bits;
            out[b * (size_t)blok + i] = (bits == 1)
                ? (code ? s : -s)
                : ((float)code - (float)max_neg) * s;
        }
    }
}

static void dequant_blocks(const Tensor *t, uint64_t b0, size_t nblok,
                           float *out) {
    const uint8_t *base = tensor_data(t)
                        + (size_t)(b0 * (uint64_t)t->block_bytes);
    if (t->bits == 4 && t->blok == 32 && t->block_bytes == 18) {
        qnm_dequant(base, 0, nblok, 4, 32, out);
    } else {
        dequant_generic(base, nblok, t->bits, t->blok, t->block_bytes, out);
    }
}

/* Satu nilai FP16 dari 4 aliran nibble (mode fp16-split4). */
static float split4_value(const Tensor *t, uint64_t e) {
    const uint8_t *b = tensor_data(t);
    size_t stride = (size_t)(t->n_pad / 2);
    size_t p = (size_t)(e >> 1);
    int sh = (int)(e & 1u) * 4;
    uint16_t u = (uint16_t)(((b[p] >> sh) & 0x0Fu)
               | (((b[stride + p] >> sh) & 0x0Fu) << 4)
               | (((b[2 * stride + p] >> sh) & 0x0Fu) << 8)
               | (((b[3 * stride + p] >> sh) & 0x0Fu) << 12));
    return qnm_f16_to_f32(u);
}

static void split4_range_to_f32(const Tensor *t, uint64_t e0, size_t n,
                                float *out) {
    const uint8_t *b = tensor_data(t);
    size_t stride = (size_t)(t->n_pad / 2);

    for (size_t i = 0; i < n; i++) {
        uint64_t e = e0 + i;
        size_t p = (size_t)(e >> 1);
        int sh = (int)(e & 1u) * 4;
        uint16_t u = (uint16_t)(((b[p] >> sh) & 0x0Fu)
                   | (((b[stride + p] >> sh) & 0x0Fu) << 4)
                   | (((b[2 * stride + p] >> sh) & 0x0Fu) << 8)
                   | (((b[3 * stride + p] >> sh) & 0x0Fu) << 12));
        out[i] = qnm_f16_to_f32(u);
    }
}

/* Satu nilai INT8 + skala f16 dari 2 aliran nibble (mode fp8-split2).
 * Layout harus cocok dengan quant_256.py:
 *   data = [nibble_low_plane][nibble_high_plane]  (masing2 n_pad/2 byte)
 *   lalu  [skala f16 per blok]                     (n_blok * 2 byte)
 *   u8 = (nib_hi << 4) | nib_lo ;  nilai = (u8 - 128) * skala_blok
 */
static void fp8_split2_range_to_f32(const Tensor *t, uint64_t e0, size_t n,
                                    float *out) {
    const uint8_t *b = tensor_data(t);
    size_t stride = (size_t)(t->n_pad / 2);
    const uint8_t *scales = b + t->n_pad;
    uint64_t blok = (uint64_t)t->blok;
    uint64_t cur_blk = UINT64_MAX;
    float s = 0.0f;

    for (size_t i = 0; i < n; i++) {
        uint64_t e = e0 + i;
        uint64_t blk = e / blok;
        if (blk != cur_blk) {
            cur_blk = blk;
            const uint8_t *sp = scales + blk * 2u;
            s = qnm_f16_to_f32((uint16_t)(sp[0] | ((uint16_t)sp[1] << 8)));
        }
        size_t p = (size_t)(e >> 1);
        int sh = (int)(e & 1u) * 4;
        uint8_t lo = (uint8_t)((b[p] >> sh) & 0x0Fu);
        uint8_t hi = (uint8_t)((b[stride + p] >> sh) & 0x0Fu);
        uint8_t u8 = (uint8_t)(lo | (hi << 4));
        out[i] = (float)((int)u8 - 128) * s;
    }
}

/* Satu nilai INT4 + skala f16 dari 2 nilai per U8 (mode fp4-split2).
 * Layout (kompatibel quant4.py INT4 / fp4-split2):
 *   data = [n_pad/2 byte data][2 INT4 per byte, low=even, high=odd, u4 = q+8]
 *   skala = [n_blok * 2 byte f16 per blok]
 *   nilai = (u4 - 8) * skala_blok
 */
static void fp4_split2_range_to_f32(const Tensor *t, uint64_t e0, size_t n,
                                    float *out) {
    const uint8_t *b = tensor_data(t);
    size_t stride = (size_t)(t->n_pad / 2);
    const uint8_t *scales = b + stride;
    uint64_t blok = (uint64_t)t->blok;
    uint64_t cur_blk = UINT64_MAX;
    uint64_t blk_end = 0;
    float s = 0.0f;

    size_t i = 0;
    while (i < n) {
        uint64_t e = e0 + i;
        uint64_t blk = e / blok;
        if (blk != cur_blk) {
            cur_blk = blk;
            blk_end = (blk + 1u) * blok;
            const uint8_t *sp = scales + blk * 2u;
            s = qnm_f16_to_f32((uint16_t)(sp[0] | ((uint16_t)sp[1] << 8)));
        }
        if ((e & 1u) == 0 && i + 1u < n && e + 1u < blk_end) {
            uint8_t bytev = b[(size_t)(e >> 1)];
            out[i]     = (float)((int)(bytev & 0x0Fu) - 8) * s;
            out[i + 1] = (float)((int)(bytev >> 4)   - 8) * s;
            i += 2;
        } else {
            size_t p = (size_t)(e >> 1);
            int sh = (int)(e & 1u) * 4;
            uint8_t u4 = (uint8_t)((b[p] >> sh) & 0x0Fu);
            out[i] = (float)((int)u4 - 8) * s;
            i++;
        }
    }
}

static inline float dr9_q2_elem(const uint8_t *q2_base, uint32_t idx, int blok, int blkb2) {
    uint32_t b = idx / (uint32_t)blok;
    uint32_t o = idx - b * (uint32_t)blok;
    const uint8_t *bp = q2_base + (size_t)b * (size_t)blkb2;
    float s = qnm_f16_to_f32((uint16_t)(bp[0] | ((uint16_t)bp[1] << 8)));
    uint8_t bytev = bp[2 + (o >> 2)];
    uint32_t code = (bytev >> ((o & 3u) * 2u)) & 0x03u;
    return ((float)code - 2.0f) * s;
}

static inline float dr9_q4_elem(const uint8_t *q4_base, uint32_t idx, int bits, int blok, int blkb4) {
    uint32_t b = idx / (uint32_t)blok;
    uint32_t o = idx - b * (uint32_t)blok;
    const uint8_t *bp = q4_base + (size_t)b * (size_t)blkb4;
    float s = qnm_f16_to_f32((uint16_t)(bp[0] | ((uint16_t)bp[1] << 8)));
    if (bits == 4) {
        uint8_t bytev = bp[2 + (o >> 1)];
        uint32_t code = (o & 1u) ? (bytev >> 4) : (bytev & 0x0Fu);
        return ((float)code - 8.0f) * s;
    }
    uint32_t max_neg = 1u << (bits - 1);
    uint32_t mask = (1u << bits) - 1u;
    uint32_t bitpos = o * (uint32_t)bits;
    uint32_t bytepos = bitpos >> 3;
    uint32_t shift = bitpos & 7u;
    uint32_t w = (uint32_t)bp[2 + bytepos];
    if (shift + (uint32_t)bits > 8u)
        w |= (uint32_t)bp[3 + bytepos] << 8;
    if (shift + (uint32_t)bits > 16u)
        w |= (uint32_t)bp[4 + bytepos] << 16;
    uint32_t code = (w >> shift) & mask;
    return ((float)code - (float)max_neg) * s;
}

static void dr9_all_to_f32(const Tensor *t, float *out) {
    const uint8_t *td = tensor_data(t);
    for (int k = 0; k < t->n_dr9_chunks; k++) {
        const Dr9Chunk *ch = &t->dr9_chunks[k];
        const uint8_t *mp = td + ch->mask_off;
        const uint8_t *q2p = td + ch->q2_off;
        const uint8_t *q4p = td + ch->q4_off;
        float *op = out + ch->elem_start;
        uint32_t i2 = 0, i4 = 0;
        for (uint32_t i = 0; i < ch->elem_count; i++) {
            if ((mp[i >> 3] >> (i & 7u)) & 1u)
                op[i] = dr9_q2_elem(q2p, i2++, t->blok, t->block_bytes_36);
            else
                op[i] = dr9_q4_elem(q4p, i4++, t->bits, t->blok, t->block_bytes);
        }
    }
}

static void dr9_row_f32(const Tensor *t, uint32_t row, uint32_t ncol, float *out) {
    const uint8_t *td = tensor_data(t);
    uint32_t c = t->dr9_row_c0[row];
    uint32_t i2 = t->dr9_row_q2[row];
    const Dr9Chunk *ch = &t->dr9_chunks[c];
    uint32_t in_c = (uint32_t)((uint64_t)row * (uint64_t)ncol - ch->elem_start);
    uint32_t i4 = in_c - i2;
    const uint8_t *mp = td + ch->mask_off;
    const uint8_t *q2p = td + ch->q2_off;
    const uint8_t *q4p = td + ch->q4_off;

    for (uint32_t col = 0; col < ncol; col++) {
        if (in_c >= ch->elem_count) {
            c++;
            ch = &t->dr9_chunks[c];
            in_c = 0;
            i2 = 0;
            i4 = 0;
            mp = td + ch->mask_off;
            q2p = td + ch->q2_off;
            q4p = td + ch->q4_off;
        }
        if ((mp[in_c >> 3] >> (in_c & 7u)) & 1u)
            out[col] = dr9_q2_elem(q2p, i2++, t->blok, t->block_bytes_36);
        else
            out[col] = dr9_q4_elem(q4p, i4++, t->bits, t->blok, t->block_bytes);
        in_c++;
    }
}

static float row_dot_dr9(const Tensor *t, uint32_t row, uint32_t ncol, const float *x) {
    const uint8_t *td = tensor_data(t);
    uint32_t c = t->dr9_row_c0[row];
    uint32_t i2 = t->dr9_row_q2[row];
    const Dr9Chunk *ch = &t->dr9_chunks[c];
    uint32_t in_c = (uint32_t)((uint64_t)row * (uint64_t)ncol - ch->elem_start);
    uint32_t i4 = in_c - i2;
    const uint8_t *mp = td + ch->mask_off;
    const uint8_t *q2p = td + ch->q2_off;
    const uint8_t *q4p = td + ch->q4_off;

    float acc = 0.0f;
    for (uint32_t col = 0; col < ncol; col++) {
        if (in_c >= ch->elem_count) {
            c++;
            ch = &t->dr9_chunks[c];
            in_c = 0;
            i2 = 0;
            i4 = 0;
            mp = td + ch->mask_off;
            q2p = td + ch->q2_off;
            q4p = td + ch->q4_off;
        }
        float w = ((mp[in_c >> 3] >> (in_c & 7u)) & 1u)
                ? dr9_q2_elem(q2p, i2++, t->blok, t->block_bytes_36)
                : dr9_q4_elem(q4p, i4++, t->bits, t->blok, t->block_bytes);
        acc += w * x[col];
        in_c++;
    }
    return acc;
}

static void tensor_to_f32(const Tensor *t, float *out) {
    uint64_t n = tensor_nelem(t);
    if (t->mode == T_DR9) {
        dr9_all_to_f32(t, out);
        return;
    }
    if (t->mode == T_QNM) {
        /* dequant_blocks menulis blok penuh (padding); bila n tidak kelipatan
         * blok (mis. q_norm Gemma4 16 elemen), dequant ke buffer sementara. */
        size_t padded = (size_t)t->nblok * (size_t)t->blok;
        if (padded == (size_t)n) {
            dequant_blocks(t, 0, (size_t)t->nblok, out);
        } else {
            float *tmp = xmalloc(padded * sizeof(float));
            dequant_blocks(t, 0, (size_t)t->nblok, tmp);
            memcpy(out, tmp, (size_t)n * sizeof(float));
            free(tmp);
        }
        return;
    }
    if (t->mode == T_SPLIT4) {
        split4_range_to_f32(t, 0, (size_t)n, out);
        return;
    }
    if (t->mode == T_FP8_SPLIT2) {
        fp8_split2_range_to_f32(t, 0, (size_t)n, out);
        return;
    }
    if (t->mode == T_FP4_SPLIT2) {
        fp4_split2_range_to_f32(t, 0, (size_t)n, out);
        return;
    }

    const uint8_t *raw = tensor_data(t);
    if (!strcmp(t->dtype, "F32")) {
        memcpy(out, raw, (size_t)n * 4);
    } else if (!strcmp(t->dtype, "F16")) {
        const uint16_t *h = (const uint16_t *)raw;
        for (uint64_t i = 0; i < n; i++) out[i] = qnm_f16_to_f32(h[i]);
    } else if (!strcmp(t->dtype, "BF16")) {
        const uint16_t *h = (const uint16_t *)raw;
        for (uint64_t i = 0; i < n; i++) {
            uint32_t u = (uint32_t)h[i] << 16;
            float f;
            memcpy(&f, &u, 4);
            out[i] = f;
        }
    } else {
        fatal("tensor_to_f32: dtype '%s' tidak didukung", t->dtype);
    }
}

static void tensor_row_f32(const Tensor *t, uint32_t row, uint32_t ncol,
                           float *out) {
    if (t->mode == T_DR9) {
        dr9_row_f32(t, row, ncol, out);
        return;
    }
    if (t->mode == T_QNM) {
        uint64_t e0 = (uint64_t)row * ncol;
        uint64_t b0 = e0 / (uint64_t)t->blok;
        uint64_t b1 = (e0 + ncol - 1) / (uint64_t)t->blok;
        size_t nb = (size_t)(b1 - b0 + 1);

        if (e0 % (uint64_t)t->blok == 0 &&
            ncol % (uint64_t)t->blok == 0) {
            dequant_blocks(t, b0, ncol / (uint32_t)t->blok, out);
        } else {
            float *tmp = xmalloc(nb * (size_t)t->blok * sizeof(float));
            dequant_blocks(t, b0, nb, tmp);
            uint64_t skip = e0 - b0 * (uint64_t)t->blok;
            memcpy(out, tmp + skip, (size_t)ncol * sizeof(float));
            free(tmp);
        }
        return;
    }
    if (t->mode == T_SPLIT4) {
        split4_range_to_f32(t, (uint64_t)row * ncol, ncol, out);
        return;
    }
    if (t->mode == T_FP8_SPLIT2) {
        fp8_split2_range_to_f32(t, (uint64_t)row * ncol, ncol, out);
        return;
    }
    if (t->mode == T_FP4_SPLIT2) {
        fp4_split2_range_to_f32(t, (uint64_t)row * ncol, ncol, out);
        return;
    }

    int esz = dtype_size(t->dtype);
    const uint8_t *raw = tensor_data(t)
                       + (size_t)row * ncol * (size_t)esz;
    if (!strcmp(t->dtype, "F32")) {
        memcpy(out, raw, (size_t)ncol * 4);
    } else if (!strcmp(t->dtype, "F16")) {
        const uint16_t *h = (const uint16_t *)raw;
        for (uint32_t i = 0; i < ncol; i++) out[i] = qnm_f16_to_f32(h[i]);
    } else if (!strcmp(t->dtype, "BF16")) {
        const uint16_t *h = (const uint16_t *)raw;
        for (uint32_t i = 0; i < ncol; i++) {
            uint32_t u = (uint32_t)h[i] << 16;
            float f;
            memcpy(&f, &u, 4);
            out[i] = f;
        }
    } else {
        fatal("tensor_row_f32: dtype '%s' tidak didukung", t->dtype);
    }
}

/* Dot satu baris tensor fp16-split4: dua nilai per byte, tanpa dequant
 * buffer perantara. */
static float row_dot_split4(const Tensor *t, uint32_t row, uint32_t ncol,
                            const float *x) {
    uint64_t e0 = (uint64_t)row * ncol;
    const uint8_t *b = tensor_data(t);
    size_t stride = (size_t)(t->n_pad / 2);
    float acc = 0.0f;
    uint32_t c = 0;

    if ((e0 & 1u) == 0) {
        for (; c + 1 < ncol; c += 2) {
            size_t p = (size_t)((e0 + c) >> 1);
            uint8_t b0 = b[p], b1 = b[stride + p];
            uint8_t b2 = b[2 * stride + p], b3 = b[3 * stride + p];
            uint16_t lo = (uint16_t)((b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4)
                         | ((b2 & 0x0Fu) << 8) | ((b3 & 0x0Fu) << 12));
            uint16_t hi = (uint16_t)((b0 >> 4) | ((b1 >> 4) << 4)
                         | ((b2 >> 4) << 8) | ((b3 >> 4) << 12));
            acc += qnm_f16_to_f32(lo) * x[c]
                 + qnm_f16_to_f32(hi) * x[c + 1];
        }
    }
    for (; c < ncol; c++)
        acc += split4_value(t, e0 + c) * x[c];
    return acc;
}

/* Dot satu baris tensor fp8-split2: 2 aliran nibble INT8 + skala f16 per blok. */
static float row_dot_fp8_split2(const Tensor *t, uint32_t row, uint32_t ncol,
                                const float *x) {
    uint64_t e0 = (uint64_t)row * ncol;
    const uint8_t *b = tensor_data(t);
    size_t stride = (size_t)(t->n_pad / 2);
    const uint8_t *scales = b + t->n_pad;
    uint64_t blok = (uint64_t)t->blok;
    uint64_t cur_blk = e0 / blok;
    uint64_t blk_end = (cur_blk + 1u) * blok;
    const uint8_t *sp = scales + cur_blk * 2u;
    float s = qnm_f16_to_f32((uint16_t)(sp[0] | ((uint16_t)sp[1] << 8)));

    float total = 0.0f;
    float blk_acc = 0.0f;
    uint32_t c = 0;

    while (c < ncol) {
        uint64_t e = e0 + c;
        if (e >= blk_end) {
            total += blk_acc * s;
            blk_acc = 0.0f;
            cur_blk = e / blok;
            blk_end = (cur_blk + 1u) * blok;
            sp = scales + cur_blk * 2u;
            s = qnm_f16_to_f32((uint16_t)(sp[0] | ((uint16_t)sp[1] << 8)));
        }
        if ((e & 1u) == 0 && (uint64_t)c + 1u < ncol && e + 1u < blk_end) {
            size_t p = (size_t)(e >> 1);
            uint8_t b0 = b[p], b1 = b[stride + p];
            uint8_t u0 = (uint8_t)((b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4));
            uint8_t u1 = (uint8_t)((b0 >> 4)    | ((b1 >> 4) << 4));
            blk_acc += (float)((int)u0 - 128) * x[c]
                     + (float)((int)u1 - 128) * x[c + 1];
            c += 2;
        } else {
            size_t p = (size_t)(e >> 1);
            int sh = (int)(e & 1u) * 4;
            uint8_t u8 = (uint8_t)(((b[p] >> sh) & 0x0Fu)
                       | (((b[stride + p] >> sh) & 0x0Fu) << 4));
            blk_acc += (float)((int)u8 - 128) * x[c];
            c++;
        }
    }
    total += blk_acc * s;
    return total;
}

/* Dot satu baris tensor fp4-split2: 2 nilai INT4 per U8 + skala f16 per blok. */
static float row_dot_fp4_split2(const Tensor *t, uint32_t row, uint32_t ncol,
                                const float *x) {
    uint64_t e0 = (uint64_t)row * ncol;
    const uint8_t *b = tensor_data(t);
    size_t stride = (size_t)(t->n_pad / 2);
    const uint8_t *scales = b + stride;
    uint64_t blok = (uint64_t)t->blok;
    uint64_t cur_blk = e0 / blok;
    uint64_t blk_end = (cur_blk + 1u) * blok;
    const uint8_t *sp = scales + cur_blk * 2u;
    float s = qnm_f16_to_f32((uint16_t)(sp[0] | ((uint16_t)sp[1] << 8)));

    float total = 0.0f;
    float blk_acc = 0.0f;
    uint32_t c = 0;

    while (c < ncol) {
        uint64_t e = e0 + c;
        if (e >= blk_end) {
            total += blk_acc * s;
            blk_acc = 0.0f;
            cur_blk = e / blok;
            blk_end = (cur_blk + 1u) * blok;
            sp = scales + cur_blk * 2u;
            s = qnm_f16_to_f32((uint16_t)(sp[0] | ((uint16_t)sp[1] << 8)));
        }
        if ((e & 1u) == 0 && (uint64_t)c + 1u < ncol && e + 1u < blk_end) {
            uint8_t bytev = b[(size_t)(e >> 1)];
            blk_acc += (float)((int)(bytev & 0x0Fu) - 8) * x[c]
                     + (float)((int)(bytev >> 4)   - 8) * x[c + 1];
            c += 2;
        } else {
            size_t p = (size_t)(e >> 1);
            int sh = (int)(e & 1u) * 4;
            uint8_t u4 = (uint8_t)((b[p] >> sh) & 0x0Fu);
            blk_acc += (float)((int)u4 - 8) * x[c];
            c++;
        }
    }
    total += blk_acc * s;
    return total;
}

static float row_dot_qnm(const Tensor *t, uint32_t row, uint32_t ncol,
                         const float *x) {
    uint64_t e0 = (uint64_t)row * ncol;
    uint64_t blk = (uint64_t)t->blok;
    uint64_t b0 = e0 / blk;
    uint64_t b1 = (e0 + ncol - 1) / blk;
    float buf[8 * 64];
    float acc = 0.0f;
    uint64_t bi = b0;

    while (bi <= b1) {
        uint64_t nb = b1 - bi + 1;
        if (nb > 8) nb = 8;
        dequant_blocks(t, bi, (size_t)nb, buf);

        uint64_t cstart = bi * blk;
        uint64_t cend = (bi + nb) * blk;
        uint64_t s = e0 > cstart ? e0 : cstart;
        uint64_t e = (e0 + ncol) < cend ? (e0 + ncol) : cend;
        if (e > s) {
            size_t lo = (size_t)(s - cstart);
            size_t xi = (size_t)(s - e0);
            acc += qnm_vec_dot(buf + lo, x + xi, (size_t)(e - s));
        }
        bi += nb;
    }
    return acc;
}

static float row_dot_plain(const Tensor *t, uint32_t row, uint32_t ncol,
                           const float *x) {
    int esz = dtype_size(t->dtype);
    const uint8_t *raw = tensor_data(t)
                       + (size_t)row * ncol * (size_t)esz;
    if (!strcmp(t->dtype, "F32")) {
        return qnm_vec_dot((const float *)raw, x, ncol);
    }
    if (!strcmp(t->dtype, "F16")) {
        const uint16_t *h = (const uint16_t *)raw;
        float s = 0.0f;
        for (uint32_t i = 0; i < ncol; i++) s += qnm_f16_to_f32(h[i]) * x[i];
        return s;
    }
    if (!strcmp(t->dtype, "BF16")) {
        const uint16_t *h = (const uint16_t *)raw;
        float s = 0.0f;
        for (uint32_t i = 0; i < ncol; i++) {
            uint32_t u = (uint32_t)h[i] << 16;
            float f;
            memcpy(&f, &u, 4);
            s += f * x[i];
        }
        return s;
    }
    fatal("row_dot_plain: dtype '%s' tidak didukung", t->dtype);
    return 0.0f;
}

/* â”€â”€ aktivasi Q16 untuk kernel Q4M x Q16 â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */
static int g_exact_mode = 0;

/* Dipakai bersama oleh semua thread selama satu matvec.
 * Hanya ditulis oleh thread pemanggil, lalu dibaca paralel. */
typedef struct {
    int16_t *q;
    float   *skala;
    size_t   cap;
} Q16Act;
static Q16Act g_q16act;

typedef struct {
    int8_t *q;
    float  *skala;
    size_t  cap;
} Q8Act;
static Q8Act g_q8act;
static int g_act_q8 = 0;

static int q4m_fast(const Tensor *t, uint32_t ncol) {
    return t->mode == T_QNM && t->bits == 4 && t->blok == 32 &&
           t->block_bytes == 18 && (ncol % 32u) == 0;
}

/* Jalur cepat bobot INT8 (Q8M, blok 32 = 34 byte): kernel group AVX2. */
static int q8m_fast(const Tensor *t, uint32_t ncol) {
    return t->mode == T_QNM && t->bits == 8 && t->blok == 32 &&
           t->block_bytes == 34 && (ncol % 32u) == 0;
}

static void  q16_prepare(const float *x, uint32_t ncol);
static void  q8_prepare(const float *x, uint32_t ncol);
static float row_dot_qnm_q16(const Tensor *t, uint32_t row, uint32_t ncol);
static float row_dot_qnm_q8(const Tensor *t, uint32_t row, uint32_t ncol);
static float row_dot_qnm_f32(const Tensor *t, uint32_t row, uint32_t ncol,
                             const float *x);

static float row_dot(const Tensor *t, uint32_t row, uint32_t ncol,
                     const float *x) {
    if (t->mode == T_DR9) return row_dot_dr9(t, row, ncol, x);
    if (t->mode == T_SPLIT4) return row_dot_split4(t, row, ncol, x);
    if (t->mode == T_FP8_SPLIT2) return row_dot_fp8_split2(t, row, ncol, x);
    if (t->mode == T_FP4_SPLIT2) return row_dot_fp4_split2(t, row, ncol, x);
    if (t->mode != T_QNM) return row_dot_plain(t, row, ncol, x);
    if (!g_exact_mode && q4m_fast(t, ncol))
        return g_act_q8 ? row_dot_qnm_q8(t, row, ncol)
                        : row_dot_qnm_q16(t, row, ncol);
    if (g_exact_mode && q4m_fast(t, ncol))
        return row_dot_qnm_f32(t, row, ncol, x);
    return row_dot_qnm(t, row, ncol, x);
}

/* â”€â”€ matvec paralel â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */
static int g_nthreads = 1;

static void q16_free(void) {
    witi_aligned_free(g_q16act.q);
    witi_aligned_free(g_q16act.skala);
    g_q16act.q = NULL;
    g_q16act.skala = NULL;
    g_q16act.cap = 0;
}

static void q16_prepare(const float *x, uint32_t ncol) {
    if (g_q16act.cap < ncol) {
        if (g_q16act.cap == 0) atexit(q16_free);
        witi_aligned_free(g_q16act.q);
        witi_aligned_free(g_q16act.skala);
        size_t cap = ((size_t)ncol + 31u) & ~(size_t)31u;
        if (posix_memalign((void **)&g_q16act.q, 32,
                           cap * sizeof(int16_t)) != 0 ||
            posix_memalign((void **)&g_q16act.skala, 32,
                           (cap / 32u) * sizeof(float)) != 0)
            fatal("gagal alokasi buffer aktivasi Q16");
        g_q16act.cap = cap;
    }
    qnm_quantize_q16(x, g_q16act.q, g_q16act.skala, ncol);
}

static float row_dot_qnm_q16(const Tensor *t, uint32_t row, uint32_t ncol) {
    uint64_t b0 = (uint64_t)row * ncol / (uint64_t)t->blok;
    const uint8_t *base = tensor_data(t)
                        + (size_t)(b0 * (uint64_t)t->block_bytes);
    return qnm_vec_dot_q4m_q16(base, g_q16act.q, g_q16act.skala,
                               (size_t)(ncol / (uint32_t)t->blok));
}

static void q8_free(void) {
    witi_aligned_free(g_q8act.q);
    witi_aligned_free(g_q8act.skala);
    g_q8act.q = NULL;
    g_q8act.skala = NULL;
    g_q8act.cap = 0;
}

static void q8_prepare(const float *x, uint32_t ncol) {
    if (g_q8act.cap < ncol) {
        if (g_q8act.cap == 0) atexit(q8_free);
        witi_aligned_free(g_q8act.q);
        witi_aligned_free(g_q8act.skala);
        size_t cap = ((size_t)ncol + 31u) & ~(size_t)31u;
        if (posix_memalign((void **)&g_q8act.q, 32, cap * sizeof(int8_t)) != 0 ||
            posix_memalign((void **)&g_q8act.skala, 32,
                           (cap / 32u) * sizeof(float)) != 0)
            fatal("gagal alokasi buffer aktivasi Q8");
        g_q8act.cap = cap;
    }
    qnm_quantize_q8_0(x, g_q8act.q, g_q8act.skala, ncol);
}

static float row_dot_qnm_q8(const Tensor *t, uint32_t row, uint32_t ncol) {
    uint64_t b0 = (uint64_t)row * ncol / (uint64_t)t->blok;
    const uint8_t *base = tensor_data(t)
                        + (size_t)(b0 * (uint64_t)t->block_bytes);
    return qnm_vec_dot_q4m_q8(base, g_q8act.q, g_q8act.skala,
                              (size_t)(ncol / (uint32_t)t->blok));
}

static float row_dot_qnm_f32(const Tensor *t, uint32_t row, uint32_t ncol,
                             const float *x) {
    uint64_t b0 = (uint64_t)row * ncol / (uint64_t)t->blok;
    const uint8_t *base = tensor_data(t)
                        + (size_t)(b0 * (uint64_t)t->block_bytes);
    return qnm_vec_dot_q4m_f32(base, x,
                               (size_t)(ncol / (uint32_t)t->blok));
}

/* Satu panggilan GROUP untuk satu matriks pada rentang baris [r0, r1):
 * kind 1 = bobot INT8 (Q8M -> kernel AVX2), kind 0 = bobot INT4
 * (Q4M -> kernel AVX2 per-baris, fallback SSE2 grouped) dengan aktivasi
 * Q16/Q8 yang sudah disiapkan. */
static void matvec_rows_grouped(const uint8_t *base, int kind, size_t row_bytes,
                                float *y, uint32_t r0, uint32_t r1,
                                const float *x,
                                const int16_t *q16, const int8_t *q8,
                                const float *skala, size_t nb) {
    if (kind == 1) {
        qnm_matvec_q8m_f32_rows(base, row_bytes, y, r0, r1, x, nb);
    } else if (g_act_q8) {
        qnm_matvec_q4m_q8_rows(base, row_bytes, y, r0, r1, q8, skala, nb);
    } else {
        qnm_matvec_q4m_q16_rows(base, row_bytes, y, r0, r1, q16, skala, nb);
    }
}

/*
 * Thread pool persisten: membuat thread per matvec sangat mahal: ~7 matvec/layer x 26 layer.
 * Pool ini dibuat sekali dan dipakai ulang untuk semua matvec.
 */
typedef void (*PoolRangeFn)(void *ctx, uint32_t r0, uint32_t r1);

typedef struct {
#ifdef _WIN32
    CRITICAL_SECTION mu;
    CONDITION_VARIABLE cv_start;
    CONDITION_VARIABLE cv_done;
    HANDLE           th[MAX_THREADS];
#else
    pthread_mutex_t mu;
    pthread_cond_t  cv_start;
    pthread_cond_t  cv_done;
    pthread_t       th[MAX_THREADS];
#endif
    int             nthreads;   /* total worker termasuk thread utama */
    int             started;    /* jumlah thread pool yang dibuat */
    int             shutdown;
    uint64_t        gen;
    int             active;
    PoolRangeFn     fn;
    void           *ctx;
    uint32_t        rows;
} ThreadPool;

static ThreadPool g_pool;
static void pool_shutdown(void);

#ifdef _WIN32
static unsigned __stdcall pool_worker(void *arg) {
    int tid = (int)(intptr_t)arg;      /* 1..nthreads-1; 0 = thread utama */
    uint64_t seen = 0;

    EnterCriticalSection(&g_pool.mu);
    for (;;) {
        while (!g_pool.shutdown && g_pool.gen == seen)
            SleepConditionVariableCS(&g_pool.cv_start, &g_pool.mu, INFINITE);
        if (g_pool.shutdown) break;
        seen = g_pool.gen;

        PoolRangeFn fn = g_pool.fn;
        void *ctx = g_pool.ctx;
        uint32_t rows = g_pool.rows;
        int nt = g_pool.nthreads;
        LeaveCriticalSection(&g_pool.mu);

        uint32_t r0 = (uint32_t)((uint64_t)rows * (uint64_t)tid / (uint64_t)nt);
        uint32_t r1 = (uint32_t)((uint64_t)rows * (uint64_t)(tid + 1) / (uint64_t)nt);
        if (r0 < r1) fn(ctx, r0, r1);

        EnterCriticalSection(&g_pool.mu);
        if (--g_pool.active == 0) WakeConditionVariable(&g_pool.cv_done);
    }
    LeaveCriticalSection(&g_pool.mu);
    return 0;
}

static void pool_init(int nt) {
    if (nt <= 1 || g_pool.started) return;
    if (nt > MAX_THREADS) nt = MAX_THREADS;
    memset(&g_pool, 0, sizeof(g_pool));
    InitializeCriticalSection(&g_pool.mu);
    InitializeConditionVariable(&g_pool.cv_start);
    InitializeConditionVariable(&g_pool.cv_done);
    g_pool.nthreads = nt;
    for (int i = 1; i < nt; i++) {
        uintptr_t h = _beginthreadex(NULL, 0, pool_worker,
                                     (void *)(intptr_t)i, 0, NULL);
        if (!h) fatal("gagal membuat thread pool");
        g_pool.th[g_pool.started] = (HANDLE)h;
        g_pool.started++;
    }
    atexit(pool_shutdown);
}

static void pool_run(PoolRangeFn fn, void *ctx, uint32_t rows) {
    if (rows == 0) return;
    if (g_pool.started <= 0) {
        fn(ctx, 0, rows);
        return;
    }
    EnterCriticalSection(&g_pool.mu);
    g_pool.fn = fn;
    g_pool.ctx = ctx;
    g_pool.rows = rows;
    g_pool.active = g_pool.started;
    g_pool.gen++;
    WakeAllConditionVariable(&g_pool.cv_start);
    LeaveCriticalSection(&g_pool.mu);

    uint32_t r1 = (uint32_t)((uint64_t)rows / (uint64_t)g_pool.nthreads);
    if (r1 > 0) fn(ctx, 0, r1);

    EnterCriticalSection(&g_pool.mu);
    while (g_pool.active > 0)
        SleepConditionVariableCS(&g_pool.cv_done, &g_pool.mu, INFINITE);
    LeaveCriticalSection(&g_pool.mu);
}

static void pool_shutdown(void) {
    if (!g_pool.started) return;
    EnterCriticalSection(&g_pool.mu);
    g_pool.shutdown = 1;
    WakeAllConditionVariable(&g_pool.cv_start);
    LeaveCriticalSection(&g_pool.mu);
    for (int i = 0; i < g_pool.started; i++) {
        WaitForSingleObject(g_pool.th[i], INFINITE);
        CloseHandle(g_pool.th[i]);
    }
    g_pool.started = 0;
    DeleteCriticalSection(&g_pool.mu);
}
#else
static void *pool_worker(void *arg) {
    int tid = (int)(intptr_t)arg;      /* 1..nthreads-1; 0 = thread utama */
    uint64_t seen = 0;

    pthread_mutex_lock(&g_pool.mu);
    for (;;) {
        while (!g_pool.shutdown && g_pool.gen == seen)
            pthread_cond_wait(&g_pool.cv_start, &g_pool.mu);
        if (g_pool.shutdown) break;
        seen = g_pool.gen;

        PoolRangeFn fn = g_pool.fn;
        void *ctx = g_pool.ctx;
        uint32_t rows = g_pool.rows;
        int nt = g_pool.nthreads;
        pthread_mutex_unlock(&g_pool.mu);

        uint32_t r0 = (uint32_t)((uint64_t)rows * (uint64_t)tid / (uint64_t)nt);
        uint32_t r1 = (uint32_t)((uint64_t)rows * (uint64_t)(tid + 1) / (uint64_t)nt);
        if (r0 < r1) fn(ctx, r0, r1);

        pthread_mutex_lock(&g_pool.mu);
        if (--g_pool.active == 0) pthread_cond_signal(&g_pool.cv_done);
    }
    pthread_mutex_unlock(&g_pool.mu);
    return NULL;
}

static void pool_init(int nt) {
    if (nt <= 1 || g_pool.started) return;
    if (nt > MAX_THREADS) nt = MAX_THREADS;
    memset(&g_pool, 0, sizeof(g_pool));
    pthread_mutex_init(&g_pool.mu, NULL);
    pthread_cond_init(&g_pool.cv_start, NULL);
    pthread_cond_init(&g_pool.cv_done, NULL);
    g_pool.nthreads = nt;
    for (int i = 1; i < nt; i++) {
        if (pthread_create(&g_pool.th[g_pool.started], NULL, pool_worker,
                           (void *)(intptr_t)i) != 0)
            fatal("gagal membuat thread pool");
        g_pool.started++;
    }
    atexit(pool_shutdown);
}

static void pool_run(PoolRangeFn fn, void *ctx, uint32_t rows) {
    if (rows == 0) return;
    if (g_pool.started <= 0) {
        fn(ctx, 0, rows);
        return;
    }
    pthread_mutex_lock(&g_pool.mu);
    g_pool.fn = fn;
    g_pool.ctx = ctx;
    g_pool.rows = rows;
    g_pool.active = g_pool.started;
    g_pool.gen++;
    pthread_cond_broadcast(&g_pool.cv_start);
    pthread_mutex_unlock(&g_pool.mu);

    uint32_t r1 = (uint32_t)((uint64_t)rows / (uint64_t)g_pool.nthreads);
    if (r1 > 0) fn(ctx, 0, r1);

    pthread_mutex_lock(&g_pool.mu);
    while (g_pool.active > 0)
        pthread_cond_wait(&g_pool.cv_done, &g_pool.mu);
    pthread_mutex_unlock(&g_pool.mu);
}

static void pool_shutdown(void) {
    if (!g_pool.started) return;
    pthread_mutex_lock(&g_pool.mu);
    g_pool.shutdown = 1;
    pthread_cond_broadcast(&g_pool.cv_start);
    pthread_mutex_unlock(&g_pool.mu);
    for (int i = 0; i < g_pool.started; i++)
        pthread_join(g_pool.th[i], NULL);
    g_pool.started = 0;
    pthread_mutex_destroy(&g_pool.mu);
    pthread_cond_destroy(&g_pool.cv_start);
    pthread_cond_destroy(&g_pool.cv_done);
}
#endif

typedef struct {
    const Tensor *t;
    const float  *x;
    float        *y;
    uint32_t      ncol;
} MvJob;

static void mv_range(void *arg, uint32_t r0, uint32_t r1) {
    MvJob *j = (MvJob *)arg;
    for (uint32_t r = r0; r < r1; r++)
        j->y[r] = row_dot(j->t, r, j->ncol, j->x);
}

/* Jalur cepat Q4M (INT4, blok 32): dispatch dan offset baris di-hoist keluar
 * dari loop per-baris row_dot(). Stride baris tetap (ncol/32)*18 byte dan
 * jumlah blok tetap ncol/32 untuk semua baris tensor q4m_fast. */
typedef struct {
    const uint8_t *base;
    float        *y;
    size_t        row_bytes;
    size_t        nb;
    const int16_t *q16;
    const int8_t  *q8;
    const float   *skala;
    const float   *x;
    int           is_q8m;
} MvFastJob;

static void mv_fast_range(void *arg, uint32_t r0, uint32_t r1) {
    const MvFastJob *j = (const MvFastJob *)arg;
    matvec_rows_grouped(j->base, j->is_q8m, j->row_bytes, j->y, r0, r1,
                        j->x, j->q16, j->q8, j->skala, j->nb);
}

static MvFastJob mv_fast_job(const Tensor *t, float *y, uint32_t ncol,
                             const float *x) {
    MvFastJob j;
    int is8 = q8m_fast(t, ncol);
    j.base = tensor_data(t);
    j.y = y;
    j.row_bytes = (size_t)(ncol / 32u) * (is8 ? 34u : 18u);
    j.nb = ncol / 32u;
    j.q16 = (!is8 && !g_act_q8) ? g_q16act.q : NULL;
    j.q8 = (!is8 && g_act_q8) ? g_q8act.q : NULL;
    j.skala = is8 ? NULL : (g_act_q8 ? g_q8act.skala : g_q16act.skala);
    j.x = x;
    j.is_q8m = is8;
    return j;
}

static void matvec(const Tensor *t, const float *x, float *y,
                   uint32_t rows, uint32_t ncol) {
    int fast4 = q4m_fast(t, ncol), fast8 = q8m_fast(t, ncol);
    if (!g_exact_mode && (fast4 || fast8)) {
        if (fast4) {
            if (g_act_q8) q8_prepare(x, ncol);
            else q16_prepare(x, ncol);
        }
        MvFastJob job = mv_fast_job(t, y, ncol, x);
        if (g_nthreads <= 1 || rows < 128 || ncol < 64)
            mv_fast_range(&job, 0, rows);
        else
            pool_run(mv_fast_range, &job, rows);
        return;
    }

    if (g_nthreads <= 1 || rows < 128 || ncol < 64) {
        for (uint32_t r = 0; r < rows; r++)
            y[r] = row_dot(t, r, ncol, x);
        return;
    }

    MvJob job = { t, x, y, ncol };
    pool_run(mv_range, &job, rows);
}

typedef struct {
    const Tensor *q, *k, *v;
    const float  *x;
    float        *qy, *ky, *vy;
    uint32_t      qrows, krows, ncol;
} QkvJob;

static void qkv_range(void *arg, uint32_t r0, uint32_t r1) {
    QkvJob *j = (QkvJob *)arg;
    for (uint32_t r = r0; r < r1; r++)
        j->qy[r] = row_dot(j->q, r, j->ncol, j->x);

    uint32_t kr0 = (uint32_t)((uint64_t)r0 * j->krows / j->qrows);
    uint32_t kr1 = (uint32_t)((uint64_t)r1 * j->krows / j->qrows);
    for (uint32_t r = kr0; r < kr1; r++) {
        j->ky[r] = row_dot(j->k, r, j->ncol, j->x);
        j->vy[r] = row_dot(j->v, r, j->ncol, j->x);
    }
}

typedef struct {
    const uint8_t *qb, *kb, *vb;
    float        *qy, *ky, *vy;
    size_t        row_bytes;
    size_t        nb;
    const int16_t *q16;
    const int8_t  *q8;
    const float   *skala;
    uint32_t      qrows, krows;
    const float   *x;
    int           kind_q, kind_k, kind_v;   /* 1 = bobot INT8 (grup AVX2) */
    size_t        rb_k, rb_v;
} QkvFastJob;

static void qkv_fast_range(void *arg, uint32_t r0, uint32_t r1) {
    const QkvFastJob *j = (const QkvFastJob *)arg;
    uint32_t kr0 = (uint32_t)((uint64_t)r0 * j->krows / j->qrows);
    uint32_t kr1 = (uint32_t)((uint64_t)r1 * j->krows / j->qrows);
    /* Tiap matriks diproses sebagai satu group per rentang thread:
     * q/k/v boleh campuran INT4 (SSE2 grouped) dan INT8 (AVX2 grouped). */
    matvec_rows_grouped(j->qb, j->kind_q, j->row_bytes, j->qy, r0, r1,
                        j->x, j->q16, j->q8, j->skala, j->nb);
    matvec_rows_grouped(j->kb, j->kind_k, j->rb_k, j->ky, kr0, kr1,
                        j->x, j->q16, j->q8, j->skala, j->nb);
    matvec_rows_grouped(j->vb, j->kind_v, j->rb_v, j->vy, kr0, kr1,
                        j->x, j->q16, j->q8, j->skala, j->nb);
}

static void matvec_qkv(const Tensor *q, const Tensor *k, const Tensor *v,
                       const float *x, float *qy, float *ky, float *vy,
                       uint32_t qrows, uint32_t krows, uint32_t ncol) {
    int fq = q4m_fast(q, ncol), fk = q4m_fast(k, ncol), fv = q4m_fast(v, ncol);
    int sq = q8m_fast(q, ncol), sk = q8m_fast(k, ncol), sv = q8m_fast(v, ncol);
    if (!g_exact_mode && (fq || sq) && (fk || sk) && (fv || sv)) {
        if (fq || fk || fv) {
            if (g_act_q8) q8_prepare(x, ncol);
            else q16_prepare(x, ncol);
        }
        QkvFastJob job = { tensor_data(q), tensor_data(k), tensor_data(v),
                           qy, ky, vy,
                           (size_t)(ncol / 32u) * (sq ? 34u : 18u), ncol / 32u,
                           (!g_act_q8 && (fq || fk || fv)) ? g_q16act.q : NULL,
                           (g_act_q8 && (fq || fk || fv)) ? g_q8act.q : NULL,
                           (fq || fk || fv)
                               ? (g_act_q8 ? g_q8act.skala : g_q16act.skala)
                               : NULL,
                           qrows, krows, x, sq, sk, sv,
                           (size_t)(ncol / 32u) * (sk ? 34u : 18u),
                           (size_t)(ncol / 32u) * (sv ? 34u : 18u) };
        if (g_nthreads <= 1 || qrows < 128 || ncol < 64)
            qkv_fast_range(&job, 0, qrows);
        else
            pool_run(qkv_fast_range, &job, qrows);
        return;
    }
    if (!g_exact_mode && (fq || fk || fv)) {
        if (g_act_q8) q8_prepare(x, ncol);
        else q16_prepare(x, ncol);
    }

    if (g_nthreads <= 1 || qrows < 128 || ncol < 64) {
        for (uint32_t r = 0; r < qrows; r++)
            qy[r] = row_dot(q, r, ncol, x);
        for (uint32_t r = 0; r < krows; r++) {
            ky[r] = row_dot(k, r, ncol, x);
            vy[r] = row_dot(v, r, ncol, x);
        }
        return;
    }

    QkvJob job = { q, k, v, x, qy, ky, vy, qrows, krows, ncol };
    pool_run(qkv_range, &job, qrows);
}
static inline float qnm_silu(float x) {
    /* SiLU(x) = x * sigmoid(x), bentuk numerik stabil. */
    if (x >= 0.0f) {
        float z = expf(-x);
        return x / (1.0f + z);
    } else {
        float z = expf(x);
        return x * z / (1.0f + z);
    }
}

typedef struct {
    const Tensor *gate, *up;
    const float  *x;
    float        *y;
    uint32_t      ncol;
} GuJob;

static void gu_range(void *arg, uint32_t r0, uint32_t r1) {
    GuJob *j = (GuJob *)arg;
    for (uint32_t r = r0; r < r1; r++) {
        float g = row_dot(j->gate, r, j->ncol, j->x);
        float u = row_dot(j->up, r, j->ncol, j->x);
        j->y[r] = g_llama ? (qnm_silu(g) * u) : (qnm_gelu_tanh(g) * u);
    }
}

typedef struct {
    const uint8_t *gb, *ub;
    float        *y;
    size_t        row_bytes;
    size_t        nb;
    const int16_t *q16;
    const int8_t  *q8;
    const float   *skala;
} GuFastJob;

static void gu_fast_range(void *arg, uint32_t r0, uint32_t r1) {
    const GuFastJob *j = (const GuFastJob *)arg;
    /* Group 4 baris per panggilan kernel untuk gate dan up sekaligus. */
    for (uint32_t r = r0; r < r1; ) {
        uint32_t cnt = r1 - r;
        if (cnt > 4) cnt = 4;
        float gv[4], uv[4];
        matvec_rows_grouped(j->gb + (size_t)r * j->row_bytes, 0, j->row_bytes,
                            gv, 0, cnt, NULL, j->q16, j->q8, j->skala, j->nb);
        matvec_rows_grouped(j->ub + (size_t)r * j->row_bytes, 0, j->row_bytes,
                            uv, 0, cnt, NULL, j->q16, j->q8, j->skala, j->nb);
        for (uint32_t i = 0; i < cnt; i++)
            j->y[r + i] = g_llama ? (qnm_silu(gv[i]) * uv[i])
                                  : (qnm_gelu_tanh(gv[i]) * uv[i]);
        r += cnt;
    }
}

static void matvec_gate_up(const Tensor *gate, const Tensor *up,
                           const float *x, float *y,
                           uint32_t rows, uint32_t ncol) {
    if (!g_exact_mode && q4m_fast(gate, ncol) && q4m_fast(up, ncol)) {
        if (g_act_q8) q8_prepare(x, ncol);
        else q16_prepare(x, ncol);
        GuFastJob job = { tensor_data(gate), tensor_data(up), y,
                          (size_t)(ncol / 32u) * 18u, ncol / 32u,
                          g_act_q8 ? NULL : g_q16act.q,
                          g_act_q8 ? g_q8act.q : NULL,
                          g_act_q8 ? g_q8act.skala : g_q16act.skala };
        if (g_nthreads <= 1 || rows < 128 || ncol < 64)
            gu_fast_range(&job, 0, rows);
        else
            pool_run(gu_fast_range, &job, rows);
        return;
    }
    if (!g_exact_mode &&
        (q4m_fast(gate, ncol) || q4m_fast(up, ncol))) {
        if (g_act_q8) q8_prepare(x, ncol);
        else q16_prepare(x, ncol);
    }

    if (g_nthreads <= 1 || rows < 128 || ncol < 64) {
        for (uint32_t r = 0; r < rows; r++) {
            float g = row_dot(gate, r, ncol, x);
            float u = row_dot(up, r, ncol, x);
            y[r] = g_llama ? (qnm_silu(g) * u) : (qnm_gelu_tanh(g) * u);
        }
        return;
    }

    GuJob job = { gate, up, x, y, ncol };
    pool_run(gu_range, &job, rows);
}

/* â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
 *  BOBOT MODEL + BUFFER FORWARD
 * â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â• */
typedef struct {
    Tensor *q, *k, *v, *o;
    Tensor *gate, *up, *down;
    Tensor *in_norm, *post_attn_norm, *pre_ff_norm, *post_ff_norm;
    Tensor *q_norm, *k_norm;
    float  *in_w, *post_attn_w, *pre_ff_w, *post_ff_w;
    float  *q_norm_w, *k_norm_w;
    Tensor *ple_gate, *ple_proj, *post_ple_norm;   /* Gemma4 PLE */
    float  *post_ple_w;
    float   layer_scalar;
    int     intermediate;
    int     head_dim_i;
    int     kv_heads;   /* dari bentuk tensor k/v (EmbeddingGemma2 per-layer) */
} Layer;

static Layer g_layers[512];

static float *load_norm1(const Tensor *t, int n, const char *label) {
    if ((int)tensor_nelem(t) != n)
        fatal("norm '%s' punya %llu elemen, seharusnya %d", label,
              (unsigned long long)tensor_nelem(t), n);
    float *v = xmalloc((size_t)n * sizeof(float));
    tensor_to_f32(t, v);
    /* Gemma2/3: bobot disimpan sebagai (w-1) sehingga perlu +1.
     * Gemma4 dan Llama: bobot RMSNorm dipakai langsung. */
    if (!g_gemma4 && !g_llama) {
        for (int i = 0; i < n; i++) v[i] += 1.0f;
    }
    return v;
}

static void validate_matrix(const Tensor *t, uint32_t rows, uint32_t cols,
                            const char *label) {
    if (t->ndim != 2 || t->dim[0] != rows || t->dim[1] != cols)
        fatal("bentuk '%s' tidak cocok: %llu x %llu, harus %u x %u",
              label,
              (unsigned long long)(t->ndim > 0 ? t->dim[0] : 0),
              (unsigned long long)(t->ndim > 1 ? t->dim[1] : 0),
              rows, cols);
}

static Tensor *g_final_norm = NULL;
static float  *g_final_w = NULL;
static float  *g_emb_row = NULL;
static Tensor *g_embed_ple = NULL;        /* Gemma4: embed_tokens_per_layer */
static Tensor *g_ple_model_proj = NULL;   /* Gemma4: per_layer_model_projection */
static float  *g_ple_proj_norm_w = NULL;  /* Gemma4: per_layer_projection_norm */
static Tensor *g_embed_proj = NULL;       /* EmbeddingGemma2: embedding_projection */
static int     g_embed_out_dim = 0;

static void weights_load(void) {
    if (g_cfg.n_layer > (int)(sizeof(g_layers) / sizeof(g_layers[0])))
        fatal("terlalu banyak layer: %d", g_cfg.n_layer);

    g_embed = require_tensor("model.embed_tokens.weight");
    validate_matrix(g_embed, (uint32_t)g_cfg.n_vocab,
                    (uint32_t)g_cfg.n_embd, "model.embed_tokens.weight");

    g_final_norm = require_tensor("model.norm.weight");
    g_final_w = load_norm1(g_final_norm, g_cfg.n_embd, "model.norm.weight");

    g_lm_head = find_tensor("lm_head.weight");
    if (!g_lm_head) g_lm_head = g_embed;
    validate_matrix(g_lm_head, (uint32_t)g_cfg.n_vocab,
                    (uint32_t)g_cfg.n_embd, "lm_head.weight");

    if (g_gemma4 && g_cfg.ple_dim > 0) {
        g_ple_model_proj = require_tensor("model.per_layer_model_projection.weight");
        validate_matrix(g_ple_model_proj,
                        (uint32_t)(g_cfg.n_layer * g_cfg.ple_dim),
                        (uint32_t)g_cfg.n_embd,
                        "model.per_layer_model_projection.weight");
        Tensor *ppn = require_tensor("model.per_layer_projection_norm.weight");
        g_ple_proj_norm_w = load_norm1(ppn, g_cfg.ple_dim,
                                       "model.per_layer_projection_norm.weight");
        if (!g_embed_gemma) {
            /* Gemma4 generatif: PLE juga punya lookup per token.
             * EmbeddingGemma2 projection-only (tidak ada tensor ini). */
            g_embed_ple = require_tensor("model.embed_tokens_per_layer.weight");
            validate_matrix(g_embed_ple, (uint32_t)g_cfg.n_vocab,
                            (uint32_t)(g_cfg.n_layer * g_cfg.ple_dim),
                            "model.embed_tokens_per_layer.weight");
        }
    }

    if (g_embed_gemma) {
        g_embed_proj = require_tensor("model.embedding_projection.weight");
        if (g_embed_proj->ndim != 2 || g_embed_proj->dim[1] != (uint64_t)g_cfg.n_embd)
            fatal("bentuk 'model.embedding_projection.weight' tidak cocok");
        g_embed_out_dim = (int)g_embed_proj->dim[0];
        if (g_cfg.embedding_dim > 0 && g_cfg.embedding_dim != g_embed_out_dim)
            fatal("embedding_dim config (%d) != bentuk embedding_projection (%d)",
                  g_cfg.embedding_dim, g_embed_out_dim);
    }

    for (int l = 0; l < g_cfg.n_layer; l++) {
        Layer *L = &g_layers[l];
        memset(L, 0, sizeof(*L));
        char nm[256];

        int is_local_l = layer_is_local(l);
        int hd_i = is_local_l ? g_cfg.head_dim
                              : (g_gemma4 ? g_cfg.global_head_dim : g_cfg.head_dim);
        int shared_l = g_gemma4 && (l >= g_first_shared);
        L->head_dim_i = hd_i;

        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.q_proj.weight", l);
        L->q = require_tensor(nm);
        validate_matrix(L->q, (uint32_t)(g_cfg.n_head * hd_i),
                        (uint32_t)g_cfg.n_embd, nm);

        if (!shared_l) {
            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.k_proj.weight", l);
            L->k = require_tensor(nm);
            /* kv heads per layer dari bentuk tensor: EmbeddingGemma2 layer
             * full memakai 1 kv head x 512, sisanya n_kv x head_dim. */
            if (L->k->ndim != 2 || L->k->dim[1] != (uint64_t)g_cfg.n_embd ||
                hd_i <= 0 || (L->k->dim[0] % (uint64_t)hd_i) != 0)
                fatal("bentuk '%s' tidak cocok untuk head_dim %d", nm, hd_i);
            L->kv_heads = (int)(L->k->dim[0] / (uint64_t)hd_i);

            snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.v_proj.weight", l);
            L->v = require_tensor(nm);
            validate_matrix(L->v, (uint32_t)(L->kv_heads * hd_i),
                            (uint32_t)g_cfg.n_embd, nm);
        } else {
            L->kv_heads = g_cfg.n_kv;
            L->k = NULL;   /* Gemma4: KV layer shared diabaikan, di-reuse dari produsen */
            L->v = NULL;
        }

        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.o_proj.weight", l);
        L->o = require_tensor(nm);
        validate_matrix(L->o, (uint32_t)g_cfg.n_embd,
                        (uint32_t)(g_cfg.n_head * hd_i), nm);

        snprintf(nm, sizeof(nm), "model.layers.%d.mlp.gate_proj.weight", l);
        L->gate = require_tensor(nm);
        L->intermediate = (int)L->gate->dim[0];
        if (L->intermediate > g_cfg.n_ff_max) g_cfg.n_ff_max = L->intermediate;
        validate_matrix(L->gate, (uint32_t)L->intermediate,
                        (uint32_t)g_cfg.n_embd, nm);

        snprintf(nm, sizeof(nm), "model.layers.%d.mlp.up_proj.weight", l);
        L->up = require_tensor(nm);
        validate_matrix(L->up, (uint32_t)L->intermediate,
                        (uint32_t)g_cfg.n_embd, nm);

        snprintf(nm, sizeof(nm), "model.layers.%d.mlp.down_proj.weight", l);
        L->down = require_tensor(nm);
        validate_matrix(L->down, (uint32_t)g_cfg.n_embd,
                        (uint32_t)L->intermediate, nm);

        snprintf(nm, sizeof(nm), "model.layers.%d.input_layernorm.weight", l);
        L->in_norm = require_tensor(nm);
        L->in_w = load_norm1(L->in_norm, g_cfg.n_embd, nm);

        snprintf(nm, sizeof(nm), "model.layers.%d.post_attention_layernorm.weight", l);
        L->post_attn_norm = require_tensor(nm);
        L->post_attn_w = load_norm1(L->post_attn_norm, g_cfg.n_embd, nm);

        snprintf(nm, sizeof(nm), "model.layers.%d.pre_feedforward_layernorm.weight", l);
        L->pre_ff_norm = find_tensor(nm);
        if (L->pre_ff_norm) {
            L->pre_ff_w = load_norm1(L->pre_ff_norm, g_cfg.n_embd, nm);
        } else {
            L->pre_ff_w = NULL;
        }

        snprintf(nm, sizeof(nm), "model.layers.%d.post_feedforward_layernorm.weight", l);
        L->post_ff_norm = find_tensor(nm);
        if (L->post_ff_norm) {
            L->post_ff_w = load_norm1(L->post_ff_norm, g_cfg.n_embd, nm);
        } else {
            L->post_ff_w = NULL;
        }

        L->layer_scalar = 1.0f;
        if (g_gemma4) {
            snprintf(nm, sizeof(nm), "model.layers.%d.layer_scalar", l);
            Tensor *ls = find_tensor(nm);
            if (ls) {
                float tmp1 = 1.0f;
                tensor_to_f32(ls, &tmp1);
                L->layer_scalar = tmp1;
            }
            if (g_cfg.ple_dim > 0) {
                snprintf(nm, sizeof(nm), "model.layers.%d.per_layer_input_gate.weight", l);
                L->ple_gate = require_tensor(nm);
                validate_matrix(L->ple_gate, (uint32_t)g_cfg.ple_dim,
                                (uint32_t)g_cfg.n_embd, nm);
                snprintf(nm, sizeof(nm), "model.layers.%d.per_layer_projection.weight", l);
                L->ple_proj = require_tensor(nm);
                validate_matrix(L->ple_proj, (uint32_t)g_cfg.n_embd,
                                (uint32_t)g_cfg.ple_dim, nm);
                snprintf(nm, sizeof(nm), "model.layers.%d.post_per_layer_input_norm.weight", l);
                L->post_ple_norm = require_tensor(nm);
                L->post_ple_w = load_norm1(L->post_ple_norm, g_cfg.n_embd, nm);
            }
        }

        /* q_norm/k_norm opsional: hanya ada di Gemma-3, tidak ada di Gemma-2. */
        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.q_norm.weight", l);
        L->q_norm = find_tensor(nm);
        if (L->q_norm) {
            L->q_norm_w = load_norm1(L->q_norm, hd_i, nm);
        } else {
            L->q_norm_w = NULL;
        }

        snprintf(nm, sizeof(nm), "model.layers.%d.self_attn.k_norm.weight", l);
        L->k_norm = find_tensor(nm);
        if (L->k_norm) {
            L->k_norm_w = load_norm1(L->k_norm, hd_i, nm);
        } else {
            L->k_norm_w = NULL;
        }
    }
}

typedef struct {
    float *x, *normed, *proj;
    float *q, *k, *v, *attn;
    float *ff;
    float *logits;
    float *scores;
    float *k_cache, *v_cache;
    float *rope_cos_f, *rope_sin_f, *rope_cos_l, *rope_sin_l;
    float *inv_f, *inv_l;
    float *ple_tok, *ple_in, *ple_gate;                    /* Gemma4 PLE */
    float *shared_k_s, *shared_v_s, *shared_k_f, *shared_v_f; /* Gemma4 KV sharing */
} Run;

static Run g_run;


static void run_init(void) {
    int ne = g_cfg.n_embd;
    int hd = g_cfg.head_dim;
    int half = hd / 2;

    g_run.x = xmalloc((size_t)ne * sizeof(float));
    g_run.normed = xmalloc((size_t)ne * sizeof(float));
    g_run.proj = xmalloc((size_t)ne * sizeof(float));
    g_run.q = xmalloc((size_t)g_cfg.q_dim * sizeof(float));
    g_run.k = xmalloc((size_t)g_cfg.kv_dim * sizeof(float));
    g_run.v = xmalloc((size_t)g_cfg.kv_dim * sizeof(float));
    g_run.attn = xmalloc((size_t)g_cfg.q_dim * sizeof(float));
    g_run.ff = xmalloc((size_t)(g_cfg.n_ff_max > g_cfg.n_ff ? g_cfg.n_ff_max
                                                            : g_cfg.n_ff) * sizeof(float));
    g_run.logits = xmalloc((size_t)g_cfg.n_vocab * sizeof(float));
    g_run.scores = xmalloc((size_t)g_cfg.n_ctx * sizeof(float));
    g_emb_row = xmalloc((size_t)ne * sizeof(float));

    int kv_slots = g_gemma4 ? g_first_shared : g_cfg.n_layer;
    size_t kv = (size_t)kv_slots * (size_t)g_cfg.n_ctx *
                (size_t)g_cfg.kv_dim;
    if (kv > SIZE_MAX / sizeof(float) / 2)
        fatal("KV cache terlalu besar untuk n_ctx=%d", g_cfg.n_ctx);
    g_run.k_cache = xmalloc(kv * sizeof(float));
    g_run.v_cache = xmalloc(kv * sizeof(float));

    if (g_gemma4) {
        size_t shared_stride = (size_t)g_cfg.n_ctx * (size_t)g_cfg.kv_dim;
        g_run.shared_k_s = xmalloc(shared_stride * sizeof(float));
        g_run.shared_v_s = xmalloc(shared_stride * sizeof(float));
        g_run.shared_k_f = xmalloc(shared_stride * sizeof(float));
        g_run.shared_v_f = xmalloc(shared_stride * sizeof(float));
        if (g_cfg.ple_dim > 0) {
            size_t ple_total = (size_t)g_cfg.n_layer * (size_t)g_cfg.ple_dim;
            g_run.ple_tok = xmalloc(ple_total * sizeof(float));
            g_run.ple_in = xmalloc(ple_total * sizeof(float));
            g_run.ple_gate = xmalloc((size_t)g_cfg.ple_dim * sizeof(float));
        }
    }

    int hd_max = g_gemma4 && g_cfg.global_head_dim > g_cfg.head_dim
                     ? g_cfg.global_head_dim : g_cfg.head_dim;
    int half_max = hd_max / 2;
    g_run.inv_f = xmalloc((size_t)half_max * sizeof(float));
    g_run.inv_l = xmalloc((size_t)half_max * sizeof(float));
    g_run.rope_cos_f = xmalloc((size_t)half_max * sizeof(float));
    g_run.rope_sin_f = xmalloc((size_t)half_max * sizeof(float));
    g_run.rope_cos_l = xmalloc((size_t)half_max * sizeof(float));
    g_run.rope_sin_l = xmalloc((size_t)half_max * sizeof(float));

    if (g_gemma4) {
        int half_l = g_cfg.head_dim / 2;
        int rot_f = (int)(g_cfg.rope_partial_full * (float)g_cfg.global_head_dim / 2.0f);
        if (rot_f > half_max) rot_f = half_max;
        for (int i = 0; i < half_max; i++) {
            g_run.inv_f[i] = i < rot_f
                ? (float)(1.0 / pow((double)g_cfg.rope_theta,
                                    (double)(2 * i) / (double)g_cfg.global_head_dim))
                : 0.0f;
            g_run.inv_l[i] = i < half_l
                ? (float)(1.0 / pow((double)g_cfg.rope_local,
                                    (double)(2 * i) / (double)g_cfg.head_dim))
                : 0.0f;
        }
    } else {
        double faktor = g_cfg.rope_linear ? (double)g_cfg.rope_factor : 1.0;
        for (int i = 0; i < half; i++) {
            g_run.inv_f[i] = (float)(1.0 /
                (pow((double)g_cfg.rope_theta, (double)i / (double)half) * faktor));
            g_run.inv_l[i] = (float)(1.0 / pow((double)g_cfg.rope_local,
                                               (double)i / (double)half));
        }
    }
}

static void rope_prepare(int pos) {
    int hd_max = g_gemma4 && g_cfg.global_head_dim > g_cfg.head_dim
                     ? g_cfg.global_head_dim : g_cfg.head_dim;
    int half_max = hd_max / 2;
    int half_l = g_cfg.head_dim / 2;
    for (int i = 0; i < half_max; i++) {
        double af = (double)pos * (double)g_run.inv_f[i];
        g_run.rope_cos_f[i] = (float)cos(af);
        g_run.rope_sin_f[i] = (float)sin(af);
        if (i < half_l) {
            double al = (double)pos * (double)g_run.inv_l[i];
            g_run.rope_cos_l[i] = (float)cos(al);
            g_run.rope_sin_l[i] = (float)sin(al);
        }
    }
}

static void rope_apply(float *x, int nhead, int is_local, int hd) {
    int half = hd / 2;
    const float *cs = is_local ? g_run.rope_cos_l : g_run.rope_cos_f;
    const float *sn = is_local ? g_run.rope_sin_l : g_run.rope_sin_f;

    for (int h = 0; h < nhead; h++) {
        float *v = x + (size_t)h * hd;
        for (int i = 0; i < half; i++) {
            float a = v[i];
            float b = v[i + half];
            float c = cs[i];
            float s = sn[i];
            v[i] = a * c - b * s;
            v[i + half] = b * c + a * s;
        }
    }
}

static void gemma_norm(float *out, const float *x, const float *w1, int n) {
    if (n > 8192) fatal("norm terlalu besar: %d", n);
    float tmp[8192];
    qnm_rmsnorm(x, tmp, (size_t)n, g_cfg.eps);
    for (int i = 0; i < n; i++) out[i] = tmp[i] * w1[i];
}

static void gemma_norm_head(float *v, const float *w1, int n) {
    if (n > 1024) fatal("head_dim terlalu besar: %d", n);
    float tmp[1024];
    qnm_rmsnorm(v, tmp, (size_t)n, g_cfg.eps);
    for (int i = 0; i < n; i++) v[i] = tmp[i] * w1[i];
}

/* RMSNorm per-head tanpa bobot (v_norm Gemma4, with_scale=False). */
static void rms_norm_noscale_head(float *v, int n) {
    if (n > 1024) fatal("head_dim terlalu besar: %d", n);
    float tmp[1024];
    qnm_rmsnorm(v, tmp, (size_t)n, g_cfg.eps);
    memcpy(v, tmp, (size_t)n * sizeof(float));
}

/* â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
 *  ATTENTION: TRANSFORMASI SKOR DR9 (padanan runtime.py)
 *
 *  dr9_attention_weights() di runtime.py:
 *    - skor -> kisi BF16 terdekat; root-9 == 9 memakai skor asli,
 *      selain itu memakai kuantisasi digital d/10000 (d = 6/3/9)
 *    - repetition penalty langsung pada bobot attention (1.15)
 *    - pergeseran max, penalti baris datar, skala 1.25, clamp [-15,15]
 *    - exp + noise stokastik kecil, minimum 1e-8, normalisasi
 *  softmax tetap tersedia sebagai baseline.
 * â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â• */
#define ATTN_R9_SCALE 1.0e7f

/* Kisi BF16 terdekat, round-to-nearest-even (padanan nearest_bf16 Python). */
static float nearest_bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    uint32_t v = r << 16;
    float out;
    memcpy(&out, &v, sizeof(out));
    return out;
}

/* Digital root 9 dari round(|v| * 1e7): 0..9. */
static int digital_root_9(float v) {
    if (!isfinite(v) || v == 0.0f)
        return 0;
    float scaled = fabsf(v) * ATTN_R9_SCALE;
    if (!isfinite(scaled) || (double)scaled > 9.0e18)
        scaled = (float)9.0e18;
    long long n = llrint((double)scaled);
    if (n == 0)
        return 0;
    int mod9 = (int)(n % 9);
    return mod9 == 0 ? 9 : mod9;
}

/* Kuantisasi digital runtime.py: d=6 untuk [1,4), d=3 untuk [4,7),
 * selain itu d=9; q = round((v/d)*10000); hasil = (q/10000)*d. */
static float hitung_pembulatan_digital(float v) {
    double v64 = (double)v;
    double d = (v64 >= 1.0 && v64 < 4.0) ? 6.0
             : (v64 >= 4.0 && v64 < 7.0) ? 3.0
             : 9.0;
    double q = nearbyint((v64 / d) * 10000.0);
    return (float)((q / 10000.0) * d);
}

static float dr9_transform_score(float v) {
    if (digital_root_9(v) == 9)
        return nearest_bf16(v);
    return nearest_bf16(hitung_pembulatan_digital(v));
}

/* RNG terpisah untuk noise attention; tidak mengganggu RNG sampler. */
static uint64_t g_attn_rng = 1;

static uint64_t attn_rng_next(void) {
    uint64_t x = g_attn_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_attn_rng = x;
    return x * 2685821657736338717ULL;
}

static float attn_rng_unit(void) {
    return (float)((attn_rng_next() >> 40) * (1.0 / 16777216.0));
}

static void attention_rng_init(int seed) {
    if (seed == 0) {
        seed = (int)(time(NULL) ^ (qnm_getpid() * 2654435761u));
        if (seed == 0) seed = 1;
    }
    g_attn_rng = (uint64_t)(uint32_t)seed * 2862933555777941757ULL
               + 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < 8; i++) attn_rng_next();
}

static void attention_weights(float *s, int n) {
    if (n <= 0) return;

    if (g_attention_mode == ATTN_SOFTMAX) {
        qnm_softmax(s, (size_t)n);
        return;
    }

    /* 1. Transformasi DR9 + repetition penalty pada bobot attention. */
    for (int i = 0; i < n; i++) {
        float w = dr9_transform_score(s[i]);
        s[i] = w > 0.0f ? w / 1.15f : w * 1.15f;
    }

    /* 2. Pergeseran max. */
    float mx = -INFINITY;
    for (int i = 0; i < n; i++)
        if (s[i] > mx) mx = s[i];
    if (!isfinite(mx)) mx = 0.0f;

    double mean = 0.0;
    for (int i = 0; i < n; i++) {
        s[i] -= mx;
        mean += (double)s[i];
    }
    mean /= (double)n;

    /* 3. Penalti baris datar, skala, exp, noise, normalisasi. */
    double total = 0.0;
    for (int i = 0; i < n; i++) {
        double w = (fabs((double)s[i] - mean) < 1e-2)
                 ? (double)s[i] - 0.5 : (double)s[i];
        w *= 1.25;
        if (w < -15.0) w = -15.0;
        if (w > 15.0) w = 15.0;

        double e = exp(w);
        e += ((double)attn_rng_unit() - 0.5) * 2e-3;
        if (e < 1e-8) e = 1e-8;
        s[i] = (float)e;
        total += e;
    }

    if (total > 0.0) {
        double inv = 1.0 / total;
        for (int i = 0; i < n; i++)
            s[i] = (float)((double)s[i] * inv);
    } else {
        for (int i = 0; i < n; i++) s[i] = 0.0f;
    }
}

/* â”€â”€ forward satu token â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€ */
static int g_trace = -1;
static void trace_log(const char *fmt, ...) {
    if (g_trace < 0) {
        const char *e = getenv("QNM_CHAT_TRACE");
        g_trace = (e && *e && strcmp(e, "0") != 0) ? 1 : 0;
    }
    if (!g_trace) return;
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fflush(stderr);
}

static void dbg_step(const char *msg) {
    static int dbg = -1;
    if (dbg < 0) {
        const char *e = getenv("QNM_DBG");
        dbg = (e && *e && strcmp(e, "0") != 0) ? 1 : 0;
    }
    if (dbg) { fprintf(stderr, "[dbg] %s\n", msg); fflush(stderr); }
}

static void forward_token(int tok, int pos, int want_logits) {
    if (pos < 0 || pos >= g_cfg.n_ctx)
        fatal("posisi %d di luar konteks %d", pos, g_cfg.n_ctx);
    if (tok < 0 || tok >= g_cfg.n_vocab)
        fatal("id token %d di luar vocab %d", tok, g_cfg.n_vocab);

    dbg_step("fwd: enter");
    trace_log("[trace] forward tok=%d pos=%d want_logits=%d\n", tok, pos, want_logits);
    const int ne = g_cfg.n_embd;
    const int nh = g_cfg.n_head;
    const int nkv = g_cfg.n_kv;
    const int nrep = nh / nkv;

    dbg_step("fwd: embed row");
    tensor_row_f32(g_embed, (uint32_t)tok, (uint32_t)ne, g_emb_row);
    dbg_step("fwd: embed row done");
    for (int i = 0; i < ne; i++) g_run.x[i] = g_emb_row[i] * g_cfg.embed_scale;

    if (g_gemma4 && g_cfg.ple_dim > 0) {
        int ple_total = g_cfg.n_layer * g_cfg.ple_dim;
        if (!g_embed_gemma) {
            tensor_row_f32(g_embed_ple, (uint32_t)tok, (uint32_t)ple_total, g_run.ple_tok);
            float ple_scale = sqrtf((float)g_cfg.ple_dim);
            for (int i = 0; i < ple_total; i++) g_run.ple_tok[i] *= ple_scale;
        }
        matvec(g_ple_model_proj, g_run.x, g_run.ple_in,
               (uint32_t)ple_total, (uint32_t)ne);
        float proj_scale = 1.0f / sqrtf((float)ne);
        for (int i = 0; i < ple_total; i++) g_run.ple_in[i] *= proj_scale;
        for (int l = 0; l < g_cfg.n_layer; l++)
            gemma_norm(g_run.ple_in + (size_t)l * g_cfg.ple_dim,
                       g_run.ple_in + (size_t)l * g_cfg.ple_dim,
                       g_ple_proj_norm_w, g_cfg.ple_dim);
        if (!g_embed_gemma) {
            /* EmbeddingGemma2: PLE projection-only, tanpa lookup/blend. */
            for (int i = 0; i < ple_total; i++)
                g_run.ple_in[i] = (g_run.ple_in[i] + g_run.ple_tok[i]) * 0.70710678118654752f;
        }
    }

    dbg_step("fwd: rope_prepare");
    rope_prepare(pos);
    dbg_step("fwd: rope_prepare done");

    for (int l = 0; l < g_cfg.n_layer; l++) {
        if (l < 2 || l == g_cfg.n_layer - 1) { char _b[64]; snprintf(_b,sizeof(_b),"fwd: layer %d",l); dbg_step(_b); }
        Layer *L = &g_layers[l];
        int is_local = layer_is_local(l);
        int hd_i = is_local ? g_cfg.head_dim
                            : (g_gemma4 ? g_cfg.global_head_dim : g_cfg.head_dim);
        int qd_i = nh * hd_i;
        int kvd_i = nkv * hd_i;
        int shared_l = g_gemma4 && (l >= g_first_shared);

        if (l == 0) { dbg_step("fwd: L0 norm+qkv"); trace_log("[trace] L0 norm+qkv\n"); }
        gemma_norm(g_run.normed, g_run.x, L->in_w, ne);
        if (shared_l) {
            matvec(L->q, g_run.normed, g_run.q, (uint32_t)qd_i, (uint32_t)ne);
        } else {
            matvec_qkv(L->q, L->k, L->v, g_run.normed,
                        g_run.q, g_run.k, g_run.v,
                        (uint32_t)qd_i, (uint32_t)kvd_i, (uint32_t)ne);
        }
        if (l == 0) { dbg_step("fwd: L0 attn"); trace_log("[trace] L0 attn\n"); }

        if (L->q_norm_w) {
            for (int h = 0; h < nh; h++)
                gemma_norm_head(g_run.q + (size_t)h * hd_i, L->q_norm_w, hd_i);
        }
        if (!shared_l && L->k_norm_w) {
            for (int h = 0; h < nkv; h++)
                gemma_norm_head(g_run.k + (size_t)h * hd_i, L->k_norm_w, hd_i);
        }

        rope_apply(g_run.q, nh, is_local, hd_i);
        if (!shared_l) {
            rope_apply(g_run.k, nkv, is_local, hd_i);
            if (g_gemma4) {
                for (int h = 0; h < nkv; h++)
                    rms_norm_noscale_head(g_run.v + (size_t)h * hd_i, hd_i);
            }
        }

        if (!shared_l) {
            size_t base = ((size_t)g_cache_slot[l] * (size_t)g_cfg.n_ctx + (size_t)pos) *
                          (size_t)g_cfg.kv_dim;
            memcpy(g_run.k_cache + base, g_run.k, (size_t)kvd_i * sizeof(float));
            memcpy(g_run.v_cache + base, g_run.v, (size_t)kvd_i * sizeof(float));
            if (g_gemma4 && (l == g_prod_sliding || l == g_prod_full)) {
                float *sk = is_local ? g_run.shared_k_s : g_run.shared_k_f;
                float *sv = is_local ? g_run.shared_v_s : g_run.shared_v_f;
                memcpy(sk + (size_t)pos * (size_t)g_cfg.kv_dim, g_run.k,
                       (size_t)kvd_i * sizeof(float));
                memcpy(sv + (size_t)pos * (size_t)g_cfg.kv_dim, g_run.v,
                       (size_t)kvd_i * sizeof(float));
            }
        }

        int start = 0;
        if (is_local) {
            start = pos - g_cfg.sliding_window + 1;
            if (start < 0) start = 0;
        }
        int count = pos - start + 1;

        const float *karr = shared_l ? (is_local ? g_run.shared_k_s : g_run.shared_k_f)
                                     : g_run.k_cache;
        const float *varr = shared_l ? (is_local ? g_run.shared_v_s : g_run.shared_v_f)
                                     : g_run.v_cache;
        size_t koff0 = shared_l ? 0 : (size_t)g_cache_slot[l] * (size_t)g_cfg.n_ctx;
        for (int h = 0; h < nh; h++) {
            int kvh = h / nrep;
            const float *qh = g_run.q + (size_t)h * hd_i;

            for (int t = start; t <= pos; t++) {
                size_t kb = (koff0 + (size_t)t) * (size_t)g_cfg.kv_dim
                          + (size_t)kvh * hd_i;
                float s = qnm_vec_dot(qh, karr + kb, (size_t)hd_i);
                s *= g_cfg.attn_scale;
                if (g_cfg.attn_softcap > 0.0f)
                    s = g_cfg.attn_softcap * tanhf(s / g_cfg.attn_softcap);
                g_run.scores[t - start] = s;
            }
            attention_weights(g_run.scores, count);

            float *ah = g_run.attn + (size_t)h * hd_i;
            memset(ah, 0, (size_t)hd_i * sizeof(float));
            for (int t = start; t <= pos; t++) {
                size_t vb = (koff0 + (size_t)t) * (size_t)g_cfg.kv_dim
                          + (size_t)kvh * hd_i;
                qnm_vec_axpy(varr + vb, g_run.scores[t - start],
                             ah, (size_t)hd_i);
            }
        }

        if (l == 0) { dbg_step("fwd: L0 o_proj"); trace_log("[trace] L0 o_proj\n"); }
        matvec(L->o, g_run.attn, g_run.proj, (uint32_t)ne, (uint32_t)qd_i);
        if (g_llama) {
            /* Llama: residual langsung setelah o_proj. */
            for (int i = 0; i < ne; i++) g_run.x[i] += g_run.proj[i];

            if (l == 0) { dbg_step("fwd: L0 mlp"); trace_log("[trace] L0 mlp\n"); }
            /* post_attention_layernorm di Llama = norm sebelum MLP. */
            gemma_norm(g_run.normed, g_run.x, L->post_attn_w, ne);
            matvec_gate_up(L->gate, L->up, g_run.normed, g_run.ff,
                           (uint32_t)L->intermediate, (uint32_t)ne);
            matvec(L->down, g_run.ff, g_run.proj, (uint32_t)ne,
                   (uint32_t)L->intermediate);
            for (int i = 0; i < ne; i++) g_run.x[i] += g_run.proj[i];
        } else {
            /* Gemma: norm pada output attn/ff sebelum residual add. */
            gemma_norm(g_run.normed, g_run.proj, L->post_attn_w, ne);
            for (int i = 0; i < ne; i++) g_run.x[i] += g_run.normed[i];

            if (l == 0) { dbg_step("fwd: L0 mlp"); trace_log("[trace] L0 mlp\n"); }
            gemma_norm(g_run.normed, g_run.x, L->pre_ff_w, ne);
            matvec_gate_up(L->gate, L->up, g_run.normed, g_run.ff,
                           (uint32_t)L->intermediate, (uint32_t)ne);
            matvec(L->down, g_run.ff, g_run.proj, (uint32_t)ne,
                   (uint32_t)L->intermediate);
            gemma_norm(g_run.normed, g_run.proj, L->post_ff_w, ne);
            for (int i = 0; i < ne; i++) g_run.x[i] += g_run.normed[i];
        }

        if (g_gemma4 && g_cfg.ple_dim > 0) {
            memcpy(g_run.proj, g_run.x, (size_t)ne * sizeof(float));
            matvec(L->ple_gate, g_run.x, g_run.ple_gate,
                   (uint32_t)g_cfg.ple_dim, (uint32_t)ne);
            for (int i = 0; i < g_cfg.ple_dim; i++)
                g_run.ple_gate[i] = qnm_gelu_tanh(g_run.ple_gate[i])
                                  * g_run.ple_in[(size_t)l * g_cfg.ple_dim + i];
            matvec(L->ple_proj, g_run.ple_gate, g_run.normed,
                   (uint32_t)ne, (uint32_t)g_cfg.ple_dim);
            gemma_norm(g_run.attn, g_run.normed, L->post_ple_w, ne);
            for (int i = 0; i < ne; i++) g_run.x[i] = g_run.proj[i] + g_run.attn[i];
        }
        if (g_gemma4) {
            float sc = L->layer_scalar;
            for (int i = 0; i < ne; i++) g_run.x[i] *= sc;
        }

        if (g_hidden_dump)
            memcpy(g_hidden_dump + (size_t)l * (size_t)ne, g_run.x,
                   (size_t)ne * sizeof(float));
    }

    if (!want_logits) return;

    dbg_step("fwd: lm_head");
    trace_log("[trace] lm_head\n");
    gemma_norm(g_run.normed, g_run.x, g_final_w, ne);
    matvec(g_lm_head, g_run.normed, g_run.logits,
           (uint32_t)g_cfg.n_vocab, (uint32_t)ne);


    if (g_cfg.logit_softcap > 0.0f) {
        for (int i = 0; i < g_cfg.n_vocab; i++)
            g_run.logits[i] = g_cfg.logit_softcap *
                tanhf(g_run.logits[i] / g_cfg.logit_softcap);
    }
}

/* ── EMBEDDING GEMMA (encoder): forward atas satu urutan token ──────────
 * Meniru EmbeddingGemma2EncoderLayer: attention BIDIRECTIONAL pada semua
 * layer (layer sliding: |s-t| <= sliding_window), PLE projection-only,
 * lalu RMSNorm akhir + mean pooling + embedding_projection + normalisasi
 * L2 (pipeline SentenceTransformers: pooling mean + Normalize).
 * out berukuran g_embed_out_dim dan sudah ternormalisasi L2. */
#define GEMMA_EMBED_MAX_TOKENS 2048

static void gemma_embed_forward(const int *ids, int n_tok, float *out) {
    const int ne = g_cfg.n_embd;
    const int nh = g_cfg.n_head;
    if (n_tok > GEMMA_EMBED_MAX_TOKENS) n_tok = GEMMA_EMBED_MAX_TOKENS;
    if (n_tok <= 0) fatal("urutan token kosong untuk embedding");
    int hd_max = g_cfg.head_dim;
    if (g_cfg.global_head_dim > hd_max) hd_max = g_cfg.global_head_dim;
    int qd_max = nh * hd_max;
    int kvd_max = 0;
    for (int l = 0; l < g_cfg.n_layer; l++) {
        int kvd = g_layers[l].kv_heads * g_layers[l].head_dim_i;
        if (kvd > kvd_max) kvd_max = kvd;
    }
    int ple_total = g_cfg.ple_dim > 0 ? g_cfg.n_layer * g_cfg.ple_dim : 0;

    float *hidden = xmalloc((size_t)n_tok * (size_t)ne * sizeof(float));
    float *ple_in = ple_total ? xmalloc((size_t)n_tok * (size_t)ple_total * sizeof(float)) : NULL;
    float *Q = xmalloc((size_t)n_tok * (size_t)qd_max * sizeof(float));
    float *K = xmalloc((size_t)n_tok * (size_t)kvd_max * sizeof(float));
    float *V = xmalloc((size_t)n_tok * (size_t)kvd_max * sizeof(float));
    float *attn = xmalloc((size_t)n_tok * (size_t)qd_max * sizeof(float));
    float *scores = xmalloc((size_t)n_tok * sizeof(float));
    float *normed = xmalloc((size_t)ne * sizeof(float));
    float *tmp = xmalloc((size_t)ne * sizeof(float));
    float *ff = xmalloc((size_t)g_cfg.n_ff_max * sizeof(float));
    float *pgate = ple_total ? xmalloc((size_t)g_cfg.ple_dim * sizeof(float)) : NULL;
    float *pooled = xmalloc((size_t)ne * sizeof(float));

    for (int t = 0; t < n_tok; t++) {
        float *ht = hidden + (size_t)t * (size_t)ne;
        tensor_row_f32(g_embed, (uint32_t)ids[t], (uint32_t)ne, ht);
        for (int i = 0; i < ne; i++) ht[i] *= g_cfg.embed_scale;
    }
    if (ple_total) {
        float proj_scale = 1.0f / sqrtf((float)ne);
        for (int t = 0; t < n_tok; t++) {
            float *pt = ple_in + (size_t)t * (size_t)ple_total;
            matvec(g_ple_model_proj, hidden + (size_t)t * (size_t)ne, pt,
                   (uint32_t)ple_total, (uint32_t)ne);
            for (int i = 0; i < ple_total; i++) pt[i] *= proj_scale;
            for (int l = 0; l < g_cfg.n_layer; l++)
                gemma_norm(pt + (size_t)l * g_cfg.ple_dim,
                           pt + (size_t)l * g_cfg.ple_dim,
                           g_ple_proj_norm_w, g_cfg.ple_dim);
        }
    }

    for (int l = 0; l < g_cfg.n_layer; l++) {
        Layer *L = &g_layers[l];
        int hd = L->head_dim_i;
        int kvh = L->kv_heads;
        int qd = nh * hd, kvd = kvh * hd, nrep = nh / kvh;
        int is_local = layer_is_local(l);

        for (int t = 0; t < n_tok; t++) {
            float *ht = hidden + (size_t)t * (size_t)ne;
            float *qt = Q + (size_t)t * (size_t)qd_max;
            float *kt = K + (size_t)t * (size_t)kvd_max;
            float *vt = V + (size_t)t * (size_t)kvd_max;
            gemma_norm(normed, ht, L->in_w, ne);
            matvec_qkv(L->q, L->k, L->v, normed, qt, kt, vt,
                       (uint32_t)qd, (uint32_t)kvd, (uint32_t)ne);
            if (L->q_norm_w)
                for (int h = 0; h < nh; h++)
                    gemma_norm_head(qt + (size_t)h * hd, L->q_norm_w, hd);
            if (L->k_norm_w)
                for (int h = 0; h < kvh; h++)
                    gemma_norm_head(kt + (size_t)h * hd, L->k_norm_w, hd);
            rope_prepare(t);
            rope_apply(qt, nh, is_local, hd);
            rope_apply(kt, kvh, is_local, hd);
            for (int h = 0; h < kvh; h++)
                rms_norm_noscale_head(vt + (size_t)h * hd, hd);
        }

        for (int t = 0; t < n_tok; t++) {
            float *qt = Q + (size_t)t * (size_t)qd_max;
            float *at = attn + (size_t)t * (size_t)qd_max;
            int s_lo = 0, s_hi = n_tok - 1;
            if (is_local) {
                s_lo = t - g_cfg.sliding_window; if (s_lo < 0) s_lo = 0;
                s_hi = t + g_cfg.sliding_window; if (s_hi > n_tok - 1) s_hi = n_tok - 1;
            }
            for (int h = 0; h < nh; h++) {
                const float *qh = qt + (size_t)h * hd;
                float mx = -1e30f;
                for (int s = s_lo; s <= s_hi; s++) {
                    const float *ks = K + (size_t)s * (size_t)kvd_max + (size_t)(h / nrep) * hd;
                    float dot = 0.0f;
                    for (int d = 0; d < hd; d++) dot += qh[d] * ks[d];
                    scores[s] = dot;   /* scaling=1.0 (q/k ternorm) */
                    if (dot > mx) mx = dot;
                }
                float sum = 0.0f;
                for (int s = s_lo; s <= s_hi; s++) {
                    scores[s] = expf(scores[s] - mx);
                    sum += scores[s];
                }
                float *ah = at + (size_t)h * hd;
                memset(ah, 0, (size_t)hd * sizeof(float));
                for (int s = s_lo; s <= s_hi; s++) {
                    float wgt = scores[s] / sum;
                    const float *vs = V + (size_t)s * (size_t)kvd_max + (size_t)(h / nrep) * hd;
                    for (int d = 0; d < hd; d++) ah[d] += wgt * vs[d];
                }
            }
        }

        for (int t = 0; t < n_tok; t++) {
            float *ht = hidden + (size_t)t * (size_t)ne;
            float *at = attn + (size_t)t * (size_t)qd_max;
            matvec(L->o, at, tmp, (uint32_t)ne, (uint32_t)qd);
            gemma_norm(normed, tmp, L->post_attn_w, ne);
            for (int i = 0; i < ne; i++) ht[i] += normed[i];
        }

        for (int t = 0; t < n_tok; t++) {
            float *ht = hidden + (size_t)t * (size_t)ne;
            gemma_norm(normed, ht, L->pre_ff_w, ne);
            matvec_gate_up(L->gate, L->up, normed, ff,
                           (uint32_t)L->intermediate, (uint32_t)ne);
            matvec(L->down, ff, tmp, (uint32_t)ne, (uint32_t)L->intermediate);
            gemma_norm(normed, tmp, L->post_ff_w, ne);
            for (int i = 0; i < ne; i++) ht[i] += normed[i];
        }

        if (ple_total) {
            for (int t = 0; t < n_tok; t++) {
                float *ht = hidden + (size_t)t * (size_t)ne;
                const float *pt = ple_in + (size_t)t * (size_t)ple_total
                                 + (size_t)l * (size_t)g_cfg.ple_dim;
                matvec(L->ple_gate, ht, pgate, (uint32_t)g_cfg.ple_dim, (uint32_t)ne);
                for (int i = 0; i < g_cfg.ple_dim; i++)
                    pgate[i] = qnm_gelu_tanh(pgate[i]) * pt[i];
                matvec(L->ple_proj, pgate, tmp, (uint32_t)ne, (uint32_t)g_cfg.ple_dim);
                gemma_norm(normed, tmp, L->post_ple_w, ne);
                for (int i = 0; i < ne; i++) ht[i] += normed[i];
            }
        }

        if (L->layer_scalar != 1.0f)
            for (int t = 0; t < n_tok; t++) {
                float *ht = hidden + (size_t)t * (size_t)ne;
                for (int i = 0; i < ne; i++) ht[i] *= L->layer_scalar;
            }
    }

    memset(pooled, 0, (size_t)ne * sizeof(float));
    for (int t = 0; t < n_tok; t++) {
        gemma_norm(normed, hidden + (size_t)t * (size_t)ne, g_final_w, ne);
        for (int i = 0; i < ne; i++) pooled[i] += normed[i];
    }
    for (int i = 0; i < ne; i++) pooled[i] /= (float)n_tok;
    matvec(g_embed_proj, pooled, out, (uint32_t)g_embed_out_dim, (uint32_t)ne);
    float nrm = 0.0f;
    for (int i = 0; i < g_embed_out_dim; i++) nrm += out[i] * out[i];
    nrm = sqrtf(nrm);
    if (nrm > 0.0f)
        for (int i = 0; i < g_embed_out_dim; i++) out[i] /= nrm;

    free(hidden); free(ple_in); free(Q); free(K); free(V); free(attn);
    free(scores); free(normed); free(tmp); free(ff); free(pgate); free(pooled);
}

/* Embedding satu teks (dengan awalan tugas opsional, mis. prompt ST).
 * Tokenisasi dilakukan SEBULAT string prefix+teks (batas kata antar
 * keduanya ikut BPE), dengan BOS di depan dan EOS di belakang —
 * sama seperti tokenizer HF SentenceTransformers untuk model ini. */
static void gemma_embed_text(const char *prefix, const char *text, float *out) {
    IdVec ids;
    idvec_init(&ids);
    idvec_push(&ids, g_cfg.bos);
    size_t pl = prefix ? strlen(prefix) : 0;
    size_t tl = text ? strlen(text) : 0;
    if (pl || tl) {
        char *joined = xmalloc(pl + tl + 1);
        if (pl) memcpy(joined, prefix, pl);
        if (tl) memcpy(joined + pl, text, tl);
        joined[pl + tl] = 0;
        tokenize_text(joined, pl + tl, &ids);
        free(joined);
    }
    idvec_push(&ids, g_cfg.n_eos > 0 ? g_cfg.eos[0] : 1);
    gemma_embed_forward(ids.v, (int)ids.n, out);
    idvec_free(&ids);
}

/* â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
 *  SAMPLING
 * â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â• */
typedef struct {
    float    temp;
    int      top_k;
    float    top_p;
    float    rep_penalty;
    int      rep_window;
    uint64_t rng;
} Sampler;

static Sampler  g_sampler;
static float   *g_sample_buf = NULL;
static uint32_t *g_seen = NULL;
static uint32_t  g_seen_gen = 1;

static uint64_t rng_next(void) {
    uint64_t x = g_sampler.rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_sampler.rng = x;
    return x * 2685821657736338717ULL;
}

static double rng_unit(void) {
    return (double)(rng_next() >> 11) * (1.0 / 9007199254740992.0);
}

typedef struct { float v; int id; } Cand;

static void heap_down(Cand *h, int n, int i) {
    for (;;) {
        int l = 2 * i + 1;
        int r = l + 1;
        int m = i;
        if (l < n && h[l].v < h[m].v) m = l;
        if (r < n && h[r].v < h[m].v) m = r;
        if (m == i) break;
        Cand t = h[i]; h[i] = h[m]; h[m] = t;
        i = m;
    }
}

static int sampler_pick(const int *hist, size_t n_hist) {
    const int nv = g_cfg.n_vocab;
    float *L = g_sample_buf;
    memcpy(L, g_run.logits, (size_t)nv * sizeof(float));

    /* Jangan pernah memilih token kontrol yang tidak diinginkan. */
    for (int i = 0; i < g_n_pieces; i++) {
        if (g_disallow[i]) L[i] = -1e30f;
    }
    /* Token di luar tabel tokenizer (slot gambar/reserved 4B) tidak bisa
     * dicetak oleh tokenizer; blokir agar tidak pernah terpilih. */
    for (int i = g_n_pieces; i < nv; i++) L[i] = -1e30f;

    /* Repetition penalty (hanya token unik di jendela terakhir). */
    if (g_sampler.rep_penalty > 1.0f && g_sampler.rep_window > 0 && n_hist > 0) {
        g_seen_gen++;
        if (g_seen_gen == 0) {
            memset(g_seen, 0, (size_t)nv * sizeof(uint32_t));
            g_seen_gen = 1;
        }
        size_t start = n_hist > (size_t)g_sampler.rep_window
                     ? n_hist - (size_t)g_sampler.rep_window : 0;
        for (size_t i = start; i < n_hist; i++) {
            int id = hist[i];
            if (id < 0 || id >= nv) continue;
            if (g_seen[id] == g_seen_gen) continue;
            g_seen[id] = g_seen_gen;
            float v = L[id];
            if (v > 0.0f) L[id] = v / g_sampler.rep_penalty;
            else          L[id] = v * g_sampler.rep_penalty;
        }
    }

    for (int i = 0; i < nv; i++) if (isnan(L[i])) L[i] = -1e30f;

    /* Greedy. */
    if (g_sampler.temp <= 0.0f) {
        int best = 0;
        float bv = L[0];
        for (int i = 1; i < nv; i++) {
            if (L[i] > bv) { bv = L[i]; best = i; }
        }
        return best;
    }

    float invt = 1.0f / g_sampler.temp;
    for (int i = 0; i < nv; i++) L[i] *= invt;

    int k = g_sampler.top_k;
    if (k <= 0 || k > nv) k = nv;
    if (k > 4096) k = 4096; /* cukup untuk top-p praktis */
    if (k < 1) k = 1;

    Cand *heap = xmalloc((size_t)k * sizeof(Cand));
    for (int i = 0; i < k; i++) {
        heap[i].v = L[i];
        heap[i].id = i;
    }
    for (int i = k / 2 - 1; i >= 0; i--) heap_down(heap, k, i);

    for (int i = k; i < nv; i++) {
        if (L[i] > heap[0].v) {
            heap[0].v = L[i];
            heap[0].id = i;
            heap_down(heap, k, 0);
        }
    }

    Cand *desc = xmalloc((size_t)k * sizeof(Cand));
    int m = k;
    for (int i = 0; i < k; i++) {
        desc[k - 1 - i] = heap[0];
        heap[0] = heap[--m];
        if (m > 0) heap_down(heap, m, 0);
    }
    free(heap);

    double mx = desc[0].v;
    double sum = 0.0;
    for (int i = 0; i < k; i++) {
        double p = exp((double)desc[i].v - mx);
        desc[i].v = (float)p;
        sum += p;
    }
    if (sum <= 0.0) {
        int id = desc[0].id;
        free(desc);
        return id;
    }

    int keep = k;
    if (g_sampler.top_p > 0.0f && g_sampler.top_p < 1.0f) {
        double target = (double)g_sampler.top_p * sum;
        double cum = 0.0;
        keep = 0;
        for (int i = 0; i < k; i++) {
            cum += desc[i].v;
            keep++;
            if (cum >= target) break;
        }
        if (keep < 1) keep = 1;
    }

    double cum = 0.0;
    for (int i = 0; i < keep; i++) cum += desc[i].v;
    if (cum <= 0.0) {
        int id = desc[0].id;
        free(desc);
        return id;
    }

    double r = rng_unit() * cum;
    int pick = desc[keep - 1].id;
    for (int i = 0; i < keep; i++) {
        if (r < desc[i].v) { pick = desc[i].id; break; }
        r -= desc[i].v;
    }
    free(desc);
    return pick;
}

static void sampler_seed(int seed) {
    if (seed == 0) {
        seed = (int)(time(NULL) ^ (qnm_getpid() * 2654435761u));
        if (seed == 0) seed = 1;
    }
    g_sampler.rng = (uint64_t)(uint32_t)seed * 2862933555777941757ULL + 1;
    for (int i = 0; i < 8; i++) rng_next();
}

static void sampler_init(int seed) {
    g_sample_buf = xmalloc((size_t)g_cfg.n_vocab * sizeof(float));
    g_seen = xcalloc((size_t)g_cfg.n_vocab, sizeof(uint32_t));
    sampler_seed(seed);
}

/* â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
 *  RIWAYAT CHAT + GENERASI
 * â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â• */
typedef struct {
    IdVec   hist;
    size_t *turn_start;
    size_t  n_turn, cap_turn;
    int     n_past;
} Chat;

static Chat g_chat;
static char *g_system = NULL;

static void chat_reset(void) {
    g_chat.hist.n = 0;
    /* BOS: pakai bos dari config; untuk Llama bila bos tidak valid, coba
     * cari <|begin_of_text|>. */
    int bos = g_bos_id >= 0 ? g_bos_id : g_cfg.bos;
    if ((bos < 0 || bos >= g_n_pieces) && g_llama) {
        int b = find_piece_range("<|begin_of_text|>", 17);
        if (b >= 0) bos = b;
    }
    if (bos >= 0) idvec_push(&g_chat.hist, bos);
    g_chat.n_turn = 0;
    g_chat.n_past = 0;
}

static void chat_turn_record(size_t start) {
    if (g_chat.n_turn == g_chat.cap_turn) {
        g_chat.cap_turn = g_chat.cap_turn ? g_chat.cap_turn * 2 : 16;
        g_chat.turn_start = xrealloc(g_chat.turn_start,
                                     g_chat.cap_turn * sizeof(size_t));
    }
    g_chat.turn_start[g_chat.n_turn++] = start;
}

/* Buang giliran user+asisten paling lama; pertahankan BOS. */
static int chat_drop_oldest(void) {
    Chat *c = &g_chat;
    if (c->n_turn == 0) return 0;

    if (c->n_turn == 1) {
        c->hist.n = c->turn_start[0];
        c->n_turn = 0;
        c->n_past = 0;
        return 1;
    }

    size_t drop = c->turn_start[1];
    if (drop > c->hist.n) drop = c->hist.n;
    size_t keep = c->hist.n - drop;
    memmove(c->hist.v + 1, c->hist.v + drop, keep * sizeof(int));
    c->hist.n = 1 + keep;

    size_t shift = drop - 1;
    for (size_t i = 0; i + 1 < c->n_turn; i++)
        c->turn_start[i] = c->turn_start[i + 1] - shift;
    c->n_turn--;
    c->n_past = 0;
    return 1;
}

static int chat_append_user(const char *user, int max_new, int verbose) {
    Chat *c = &g_chat;
    int first = (c->n_turn == 0);

    const char *ut = user;
    size_t un = strlen(user);
    trim_range(user, un, &ut, &un);

    /* RAG: --rag-context disisipkan di depan pertanyaan setiap giliran. */
    char *aug = NULL;
    if (g_rag_context && *g_rag_context) {
        StrBuf ab;
        sb_init(&ab);
        sb_append(&ab, "Konteks dokumen berikut dapat digunakan untuk menjawab:\n");
        sb_append(&ab, g_rag_context);
        sb_append(&ab, "\n\nPertanyaan: ");
        sb_append_n(&ab, ut, un);
        aug = ab.s;
        ut = aug;
        un = strlen(aug);
    }

    StrBuf sb;
    sb_init(&sb);
    if (g_gemma4) {
        /* Template Gemma4: <|turn>system\n...<turn|>\n<|turn>user\n...<turn|>\n<|turn>model\n */
        if (first && g_system && *g_system) {
            sb_append(&sb, "<|turn>system\n");
            sb_append(&sb, g_system);
            sb_append(&sb, "<turn|>\n");
        }
        sb_append(&sb, "<|turn>user\n");
        sb_append_n(&sb, ut, un);
        sb_append(&sb, "<turn|>\n<|turn>model\n");
    } else if (g_llama) {
        /* Template Llama 3 Instruct.
         * BOS (<|begin_of_text|>) sudah dimasukkan sebagai token di chat_reset,
         * jadi tidak ditulis ulang sebagai teks di sini. */
        if (first && g_system && *g_system) {
            sb_append(&sb, "<|start_header_id|>system<|end_header_id|>\n\n");
            sb_append(&sb, g_system);
            sb_append(&sb, "<|eot_id|>");
        }
        sb_append(&sb, "<|start_header_id|>user<|end_header_id|>\n\n");
        sb_append_n(&sb, ut, un);
        sb_append(&sb, "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n");
    } else {
        sb_append(&sb, "<start_of_turn>user\n");
        if (first && g_system && *g_system) {
            sb_append(&sb, g_system);
            sb_append(&sb, "\n\n");
        }
        sb_append_n(&sb, ut, un);
        sb_append(&sb, "<end_of_turn>\n<start_of_turn>model\n");
    }

    dbg_step("prefill: tokenize start");
    trace_log("[trace] tokenize start (len=%zu)\n", sb.n);
    IdVec tv;
    idvec_init(&tv);
    tokenize_text(sb.s ? sb.s : "", sb.n, &tv);
    sb_free(&sb);
    free(aug);
    trace_log("[trace] tokenize done (n=%zu)\n", tv.n);
    dbg_step("prefill: tokenize done");

    /* Tanpa batas (-n 0), sisakan hanya ruang untuk penutup giliran. */
    int reserve = max_new > 0 ? max_new + 8 : 8;
    if (reserve > g_cfg.n_ctx / 2) reserve = g_cfg.n_ctx / 2;
    while ((int)(c->hist.n + tv.n) + reserve > g_cfg.n_ctx &&
           c->n_turn > 0) {
        if (verbose)
            engine_logf("[konteks] memangkas giliran lama\n");
        chat_drop_oldest();
    }

    if ((int)(c->hist.n + tv.n) + reserve > g_cfg.n_ctx) {
        engine_logf("qnm_chat: pesan terlalu panjang untuk konteks %d "
                    "(butuh %zu token + ruang jawaban %d)\n",
                g_cfg.n_ctx, c->hist.n + tv.n, reserve);
        idvec_free(&tv);
        return 0;
    }

    size_t start = c->hist.n;
    for (size_t i = 0; i < tv.n; i++) idvec_push(&c->hist, tv.v[i]);
    idvec_free(&tv);
    chat_turn_record(start);

    size_t pstart = (size_t)c->n_past;
    if (pstart > c->hist.n) pstart = 0;
    dbg_step("prefill: forward loop start");
    for (size_t i = pstart; i < c->hist.n; i++) {
        if (i == pstart) dbg_step("prefill: first forward");
        forward_token(c->hist.v[i], (int)i,
                      i + 1 == c->hist.n);
    }
    dbg_step("prefill: forward loop done");
    c->n_past = (int)c->hist.n;
    return 1;
}

static void chat_finish_turn(void) {
    Chat *c = &g_chat;
    /* Llama 3: EOT sudah di-generate/di-feed sebagai stop token; jangan
     * tambahkan <end_of_turn> Gemma (itu id lain yang bukan EOT Llama). */
    if (g_llama) return;

    if (c->hist.n == 0 || c->hist.v[c->hist.n - 1] != g_end_turn_id) {
        if (c->n_past >= g_cfg.n_ctx) return;
        forward_token(g_end_turn_id, c->n_past, 0);
        idvec_push(&c->hist, g_end_turn_id);
        c->n_past++;
    }
    for (int i = 0; i < g_n_nl; i++) {
        if (c->n_past >= g_cfg.n_ctx) break;
        forward_token(g_nl_ids[i], c->n_past, 0);
        idvec_push(&c->hist, g_nl_ids[i]);
        c->n_past++;
    }
}

/* Ringkasan kecepatan generasi; selalu tampil di bawah jawaban. */
static void print_gen_stats(int produced, double dt, int verbose,
                            int stopped, int context_full, int max_new,
                            int n_past) {
    double rate = dt > 0.0 ? (double)produced / dt : 0.0;
    engine_logf("[statistik] %d token, %.2f token/detik, %.3f s",
                produced, rate, dt);
    if (verbose) {
        const char *reason = stopped ? "EOS"
                           : context_full ? "konteks"
                           : max_new > 0 ? "-n" : "selesai";
        engine_logf(", stop=%d, alasan=%s, pos=%d/%d",
                    stopped, reason, n_past, g_cfg.n_ctx);
    }
    engine_logf("\n");
}

static void chat_generate(int max_new, int verbose, qnm_engine_stats *stats) {
    Chat *c = &g_chat;
    double t0 = now_sec();
    int produced = 0;
    int stopped = 0;
    int context_full = 0;
    int cancelled = 0;
    int limit = max_new > 0 ? max_new : INT_MAX;
    dbg_step("chat_generate: start");

    for (;;) {
        if (g_cancel_req) { cancelled = 1; break; }
        if (c->n_past >= g_cfg.n_ctx) {
            context_full = 1;
            break;
        }
        if (produced >= limit) break;

        dbg_step("chat_generate: sampling");
        int tok = sampler_pick(c->hist.v, c->hist.n);
        dbg_step("chat_generate: sampled");
        if (g_stop_flag[tok]) {
            forward_token(tok, c->n_past, 0);
            idvec_push(&c->hist, tok);
            c->n_past++;
            stopped = 1;
            produced++;
            break;
        }

        print_token(tok);
        if (!g_token_cb && (g_stream || witi_isatty(1))) fflush(stdout);

        /* Maju hanya jika masih ada ruang untuk satu token berikutnya. */
        int need = (produced + 1 < limit) &&
                   (c->n_past + 1 < g_cfg.n_ctx);
        dbg_step("chat_generate: forward");
        forward_token(tok, c->n_past, need);
        dbg_step("chat_generate: forward done");
        idvec_push(&c->hist, tok);
        c->n_past++;
        produced++;
        if (!need) {
            if (produced < limit) context_full = 1;
            break;
        }
    }

    double t1 = now_sec();
    chat_finish_turn();
    if (!g_token_cb) {
        fputc('\n', stdout);
        fflush(stdout);
    }

    if (context_full)
        engine_logf("qnm_chat: batas konteks %d tercapai; "
                    "jawaban dihentikan.\n", g_cfg.n_ctx);

    print_gen_stats(produced, t1 - t0, verbose, stopped, context_full,
                    max_new, c->n_past);

    if (stats) {
        memset(stats, 0, sizeof(*stats));
        stats->tokens = produced;
        stats->seconds = t1 - t0;
        stats->tokens_per_second = t1 > t0 ? (double)produced / (t1 - t0) : 0.0;
        stats->stop_reason = cancelled ? QNM_STOP_CANCEL
                           : stopped ? QNM_STOP_EOS
                           : context_full ? QNM_STOP_CONTEXT
                           : QNM_STOP_LIMIT;
        stats->n_past = c->n_past;
        stats->context_size = g_cfg.n_ctx;
    }
}

/* â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
 *  CLI
 * â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â• */
typedef struct {
    const char *model_path;
    const char *prompt;
    const char *system;
    int   max_new;
    int   ctx;
    int   threads;
    int   top_k;
    int   rep_window;
    int   seed;
    AttentionMode attention;
    float temp;
    float top_p;
    float rep_penalty;
    const char *embed_file;    /* --embed-file: batch embedding */
    const char *embed_text;    /* --text: satu teks untuk --embed */
    const char *embed_prefix;  /* --prefix: query: / passage: */
    const char *token_ids;     /* --tokens: ids token dari tokenizer HF */
    int   embed_mode;          /* --embed */
    const char *rag_build;     /* --rag-build DIR|FILE: bangun indeks RAG */
    const char *rag_out;       /* --rag-out FILE: simpan indeks RAG */
    const char *rag_query;     /* --rag-query FILE: cari di indeks RAG */
    const char *rag_out_context; /* --rag-out-context FILE: tulis konteks */
    const char *rag_context;   /* --rag-context FILE: konteks utk generate */
    int   rag_topk;            /* --rag-topk N (baku 4) */
    int   verbose;
    int   stream;              /* --stream: stdout langsung per token */
    int   has_prompt;
} Args;

static void usage(FILE *f, const char *prog) {
    fprintf(f,
"qnm_chat %s ? chat Gemma/Llama 3 murni C dari berkas .qnm (CPU)\n"
"\n"
"Pemakaian:\n"
"  %s <model.qnm | direktori> [opsi]\n"
"\n"
"Mode:\n"
"  (tanpa -p)              mode chat interaktif\n"
"  -p, --prompt TEKS       jawab satu pertanyaan lalu keluar\n"
"\n"
"Sampling:\n"
"  -n, --max-new N         maksimum token jawaban (default 32000;\n"
"                          tetap dibatasi oleh konteks model)\n"
"  -t, --temp F            temperatur; 0 = greedy (default 0.7)\n"
"  --top-k N               top-k (default 0 = tanpa batas praktis)\n"
"  --top-p F               nucleus (default 0.90)\n"
"  --rep-penalty F         repetition penalty sampler (default 1.0)\n"
"  --rep-window N          jendela repetition penalty (default 256)\n"
"  --seed N                seed RNG (default 42; 0 = acak)\n"
"\n"
"Lainnya:\n"
"  -s, --system TEKS       system prompt (default: Bahasa Indonesia)\n"
"  --ctx N                 ukuran konteks (default 4096)\n"
"  --threads N             jumlah thread matriks (default otomatis)\n"
"  --attention MODE        dr9 (default, mengikuti runtime.py) atau softmax\n"
"  --embed                 mode embedding (model .qnm bertipe encoder/E5)\n"
"  --text TEKS             teks yang di-embedding (dengan --embed)\n"
"  --prefix TEKS           awalan, mis. 'query: ' atau 'passage: '\n"
"  --embed-file FILE       batch: tiap baris 'prefix<TAB>teks'\n"
"  --tokens ID,...         gunakan id token dari tokenizer HF (E5)\n"
"  --rag-build DIR         embed dokumen .txt/.md di DIR jadi indeks RAG\n"
"                          (model embedding; wajib --rag-out FILE)\n"
"  --rag-out FILE          berkas indeks hasil --rag-build\n"
"  --rag-query FILE        cari teks --text di indeks RAG, cetak teratas\n"
"  --rag-topk N            jumlah hasil RAG (baku 4)\n"
"  --rag-out-context FILE  tulis konteks hasil pencarian ke FILE\n"
"  --rag-context FILE      sisipkan FILE konteks ke prompt generate\n"
"  --stream                flush stdout setiap token (untuk streaming UI)\n"
"  -v, --verbose           info tambahan ke stderr\n"
"  -h, --help              bantuan ini\n"
"\n"
"Lingkungan:\n"
"  QNM_CHAT_EXACT=1        dot Q4M x FP32 presisi penuh (lebih lambat)\n"
"  QNM_CHAT_NO_POPULATE=1  matikan prefault mmap untuk model > RAM\n"
"\n"
"Contoh:\n"
"  %s /home/witi/data/gemma3-4b-it-text-q4m/model.qnm\n"
"  %s /home/witi/data/gemma3-4b-it-text-q4m -p \"Jelaskan fotosintesis singkat.\"\n"
"  %s /home/witi/data/gemma3-4b-it-text-q4m -p \"Halo\" -t 0.7 --top-p 0.9\n",
    QNM_CHAT_VERSION, prog, prog, prog, prog);
}

static const char *arg_value(int argc, char **argv, int *i,
                             const char *opt, const char *prog) {
    if (*i + 1 >= argc) {
        fprintf(stderr, "qnm_chat: opsi '%s' butuh nilai\n", opt);
        usage(stderr, prog);
        exit(1);
    }
    return argv[++(*i)];
}

static void args_parse(int argc, char **argv, Args *a) {
    memset(a, 0, sizeof(*a));
    a->max_new = 32000;
    a->ctx = 4096;
    a->threads = 0;
    a->top_k = 0;
    a->top_p = 0.90f;
    a->temp = 0.70f;
    a->rep_penalty = 1.15f;   /* default baru: cegah loop/repetisi model */
    a->rep_window = 256;
    a->seed = 42;
    a->attention = ATTN_DR9;
    a->system = "Selalu jawab dan berikan respons dalam Bahasa Indonesia.";

    if (argc < 2) { usage(stderr, argv[0]); exit(1); }
    if (!strcmp(argv[1], "-h") || !strcmp(argv[1], "--help")) {
        usage(stdout, argv[0]);
        exit(0);
    }
    if (argv[1][0] == '-') {
        fprintf(stderr, "qnm_chat: argumen pertama harus berkas .qnm "
                        "atau direktori model\n");
        usage(stderr, argv[0]);
        exit(1);
    }
    a->model_path = argv[1];

    for (int i = 2; i < argc; i++) {
        const char *o = argv[i];
        if (!strcmp(o, "-h") || !strcmp(o, "--help")) {
            usage(stdout, argv[0]);
            exit(0);
        } else if (!strcmp(o, "-p") || !strcmp(o, "--prompt")) {
            a->prompt = arg_value(argc, argv, &i, o, argv[0]);
            a->has_prompt = 1;
        } else if (!strcmp(o, "-s") || !strcmp(o, "--system")) {
            a->system = arg_value(argc, argv, &i, o, argv[0]);
        } else if (!strcmp(o, "-n") || !strcmp(o, "--max-new")) {
            a->max_new = atoi(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "-t") || !strcmp(o, "--temp")) {
            a->temp = (float)atof(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "--top-k")) {
            a->top_k = atoi(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "--top-p")) {
            a->top_p = (float)atof(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "--rep-penalty")) {
            a->rep_penalty = (float)atof(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "--rep-window")) {
            a->rep_window = atoi(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "--seed")) {
            a->seed = (int)strtol(arg_value(argc, argv, &i, o, argv[0]), NULL, 10);
        } else if (!strcmp(o, "--attention")) {
            const char *v = arg_value(argc, argv, &i, o, argv[0]);
            if (!strcmp(v, "dr9"))
                a->attention = ATTN_DR9;
            else if (!strcmp(v, "softmax"))
                a->attention = ATTN_SOFTMAX;
            else {
                fprintf(stderr,
                    "qnm_chat: mode attention tidak dikenal '%s'\n"
                    "  pilih: dr9, softmax\n", v);
                exit(1);
            }
        } else if (!strcmp(o, "--ctx")) {
            a->ctx = atoi(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "--threads")) {
            a->threads = atoi(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "--embed")) {
            a->embed_mode = 1;
        } else if (!strcmp(o, "--text")) {
            a->embed_text = arg_value(argc, argv, &i, o, argv[0]);
        } else if (!strcmp(o, "--prefix")) {
            a->embed_prefix = arg_value(argc, argv, &i, o, argv[0]);
        } else if (!strcmp(o, "--embed-file")) {
            a->embed_file = arg_value(argc, argv, &i, o, argv[0]);
        } else if (!strcmp(o, "--tokens")) {
            a->token_ids = arg_value(argc, argv, &i, o, argv[0]);
        } else if (!strcmp(o, "--rag-build")) {
            a->rag_build = arg_value(argc, argv, &i, o, argv[0]);
        } else if (!strcmp(o, "--rag-out")) {
            a->rag_out = arg_value(argc, argv, &i, o, argv[0]);
        } else if (!strcmp(o, "--rag-query")) {
            a->rag_query = arg_value(argc, argv, &i, o, argv[0]);
        } else if (!strcmp(o, "--rag-out-context")) {
            a->rag_out_context = arg_value(argc, argv, &i, o, argv[0]);
        } else if (!strcmp(o, "--rag-context")) {
            a->rag_context = arg_value(argc, argv, &i, o, argv[0]);
        } else if (!strcmp(o, "--rag-topk")) {
            a->rag_topk = atoi(arg_value(argc, argv, &i, o, argv[0]));
        } else if (!strcmp(o, "-v") || !strcmp(o, "--verbose")) {
            a->verbose = 1;
        } else if (!strcmp(o, "--stream")) {
            a->stream = 1;
        } else {
            fprintf(stderr, "qnm_chat: opsi tidak dikenal '%s'\n", o);
            usage(stderr, argv[0]);
            exit(1);
        }
    }

    if (a->max_new < 0) a->max_new = 0;
    if (a->temp < 0.0f) a->temp = 0.0f;
    if (a->top_p < 0.0f) a->top_p = 0.0f;
    if (a->top_p > 1.0f) a->top_p = 1.0f;
    if (a->rep_penalty < 1.0f) a->rep_penalty = 1.0f;
    if (a->threads < 0) a->threads = 0;
    if (a->threads > MAX_THREADS) a->threads = MAX_THREADS;
}

static void set_default_threads(int user_threads) {
    if (user_threads > 0) {
        g_nthreads = user_threads;
        return;
    }
#ifdef _WIN32
    long n = 0;
#ifndef RelProcCore
#define RelProcCore 0  /* LOGICAL_PROCESSOR_RELATIONSHIP::RelProcCore */
#endif
    /* Hitung core FISIK: matvec GEMV terikat bandwidth memori, thread
     * SMT berlebih di atas core fisik tidak menambah (sering mengurangi). */
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelProcCore, NULL, &bytes);
    if (bytes > 0) {
        PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX buf =
            (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)malloc(bytes);
        if (buf && GetLogicalProcessorInformationEx(RelProcCore, buf, &bytes)) {
            DWORD off = 0;
            while (off < bytes) {
                PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX it =
                    (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)((char *)buf + off);
                if (it->Relationship == RelProcCore) n++;
                off += it->Size;
            }
        }
        free(buf);
    }
    if (n < 1) {
        SYSTEM_INFO si;
        GetSystemInfo(&si);
        n = (long)si.dwNumberOfProcessors;
    }
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
#endif
    if (n < 1) n = 1;
    /* Model 2B-4B biasanya paling cepat di sekitar 10 thread; lebih dari
     * itu bandwidth memori justru menjadi hambatan. */
    if (n > 10) n = 10;
    g_nthreads = (int)n;
}

static void print_info(const Args *a) {
    int nspec = 0;
    for (int i = 0; i < g_n_pieces; i++) if (g_is_special[i]) nspec++;

    char batas[64];
    if (a->max_new > 0)
        snprintf(batas, sizeof(batas), "%d token", a->max_new);
    else
        snprintf(batas, sizeof(batas), "tanpa batas (EOS/konteks)");

    int n_qnm_t = 0, n_fp4_t = 0, n_other_t = 0;
    for (int i = 0; i < g_ntensors; i++) {
        if (g_tensors[i].mode == T_QNM) n_qnm_t++;
        else if (g_tensors[i].mode == T_FP4_SPLIT2) n_fp4_t++;
        else n_other_t++;
    }
    (void)n_qnm_t; (void)n_fp4_t; (void)n_other_t;

    char sliding[64];
    if (g_cfg.has_layer_types)
        snprintf(sliding, sizeof(sliding), "%d (layer_types)",
                 g_cfg.sliding_window);
    else
        snprintf(sliding, sizeof(sliding), "%d/%d",
                 g_cfg.sliding_window, g_cfg.sliding_pattern);

    fprintf(stderr,
        "qnm_chat %s ? Gemma/Llama 3 CPU-only\n"
        "  model   : %s\n"
        "  layer   : %d, hidden %d, head %d/%d, head_dim %d, ff %d\n"
        "  vocab   : %d, ctx %d, sliding %s, eps %.1e\n"
        "  rope    : full %.0f (linear /%.0f), local %.0f, attn_scale %.6f\n"
        "  attention: %s\n"
        "  compute : Q4M x %s (tensor: %d qnm, %d fp4-split2, %d lainnya)\n"
        "  tokenizer: %d piece, %d special, byte-fallback %s\n"
        "  jawaban : %s\n"
        "  threads : %d, temp %.2f, top-k %d, top-p %.2f, rep %.2f\n",
        QNM_CHAT_VERSION, a->model_path,
        g_cfg.n_layer, g_cfg.n_embd, g_cfg.n_head, g_cfg.n_kv,
        g_cfg.head_dim, g_cfg.n_ff,
        g_cfg.n_vocab, g_cfg.n_ctx, sliding, g_cfg.eps,
        g_cfg.rope_theta, g_cfg.rope_linear ? (double)g_cfg.rope_factor : 1.0,
        g_cfg.rope_local, g_cfg.attn_scale,
        attention_name(a->attention),
        g_exact_mode ? "FP32 (exact)" : (g_act_q8 ? "Q8 integer" : "Q16 integer"),
        n_qnm_t, n_fp4_t, n_other_t,
        g_n_pieces, nspec, g_byte_id[0] >= 0 ? "ada" : "tidak",
        batas,
        g_nthreads, g_sampler.temp, g_sampler.top_k,
        g_sampler.top_p, g_sampler.rep_penalty);
}

static int handle_command(const char *line) {
    if (!strcmp(line, "/quit") || !strcmp(line, "/exit") ||
        !strcmp(line, "/keluar")) {
        return 1;
    }
    if (!strcmp(line, "/help") || !strcmp(line, "/bantuan")) {
        printf("Perintah: /reset, /system TEKS, /temp F, /topk N, "
               "/topp F, /penalty F, /help, /quit\n");
        fflush(stdout);
        return 0;
    }
    if (!strcmp(line, "/reset") || !strcmp(line, "/new")) {
        chat_reset();
        printf("Percakapan direset.\n");
        fflush(stdout);
        return 0;
    }
    if (!strncmp(line, "/system ", 8)) {
        free(g_system);
        const char *s = line + 8;
        while (*s == ' ') s++;
        g_system = *s ? xstrdup(s) : NULL;
        chat_reset();
        printf("System prompt diperbarui; percakapan direset.\n");
        fflush(stdout);
        return 0;
    }
    if (!strcmp(line, "/system")) {
        free(g_system);
        g_system = NULL;
        chat_reset();
        printf("System prompt dihapus; percakapan direset.\n");
        fflush(stdout);
        return 0;
    }
    if (!strncmp(line, "/temp ", 6)) {
        g_sampler.temp = (float)atof(line + 6);
        if (g_sampler.temp < 0.0f) g_sampler.temp = 0.0f;
        printf("temp = %.3f\n", g_sampler.temp);
        fflush(stdout);
        return 0;
    }
    if (!strncmp(line, "/topk ", 6)) {
        g_sampler.top_k = atoi(line + 6);
        printf("top-k = %d\n", g_sampler.top_k);
        fflush(stdout);
        return 0;
    }
    if (!strncmp(line, "/topp ", 6)) {
        g_sampler.top_p = (float)atof(line + 6);
        if (g_sampler.top_p < 0.0f) g_sampler.top_p = 0.0f;
        if (g_sampler.top_p > 1.0f) g_sampler.top_p = 1.0f;
        printf("top-p = %.3f\n", g_sampler.top_p);
        fflush(stdout);
        return 0;
    }
    if (!strncmp(line, "/penalty ", 9)) {
        g_sampler.rep_penalty = (float)atof(line + 9);
        if (g_sampler.rep_penalty < 1.0f) g_sampler.rep_penalty = 1.0f;
        printf("repetition penalty = %.3f\n", g_sampler.rep_penalty);
        fflush(stdout);
        return 0;
    }
    printf("Perintah tidak dikenal. Ketik /help.\n");
    fflush(stdout);
    return 0;
}

static void do_oneshot(const Args *a) {
    if (!a->has_prompt) fatal("mode one-shot membutuhkan --prompt");
    if (!chat_append_user(a->prompt, a->max_new, a->verbose))
        exit(1);
    printf("AI: ");
    fflush(stdout);
    chat_generate(a->max_new, a->verbose, NULL);
}

static void do_interactive(const Args *a) {
    int tty = witi_isatty(STDIN_FILENO);

    if (tty) {
        fprintf(stderr, "Ketik /help untuk bantuan, /quit untuk keluar.\n");
    }

    char *line = NULL;
    size_t cap = 0;
    for (;;) {
        if (tty) {
            printf("Pengguna: ");
            fflush(stdout);
        }
#ifdef _WIN32
        ptrdiff_t n = witi_getline(&line, &cap, stdin);
#else
        ptrdiff_t n = (ptrdiff_t)getline(&line, &cap, stdin);
#endif
        if (n < 0) break;
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r'))
            line[--n] = 0;

        if (tty && n > 0 && line[0] == '/') {
            if (handle_command(line)) break;
            continue;
        }
        if (n == 0) continue;

        if (!chat_append_user(line, a->max_new, a->verbose))
            continue;

        printf("AI: ");
        fflush(stdout);
        chat_generate(a->max_new, a->verbose, NULL);
    }
    free(line);
    if (tty && !feof(stdin)) fputc('\n', stderr);
}

/* Terima berkas .qnm langsung atau direktori yang berisi model.qnm. */
static char *resolve_model_path(const char *arg) {
#ifdef _WIN32
    DWORD attr = GetFileAttributesA(arg);
    if (attr == INVALID_FILE_ATTRIBUTES)
        fatal("tidak bisa membuka '%s' (Win32 error %lu)",
              arg, (unsigned long)GetLastError());

    if (attr & FILE_ATTRIBUTE_DIRECTORY) {
        char path[PATH_MAX];
        snprintf(path, sizeof(path), "%s\\model.qnm", arg);
        DWORD pattr = GetFileAttributesA(path);
        if (pattr == INVALID_FILE_ATTRIBUTES || (pattr & FILE_ATTRIBUTE_DIRECTORY))
            fatal("tidak ada model.qnm di direktori '%s'", arg);
        return xstrdup(path);
    }
    return xstrdup(arg);
#else
    struct stat st;
    if (stat(arg, &st) != 0)
        fatal("tidak bisa membuka '%s': %s", arg, strerror(errno));

    if (S_ISREG(st.st_mode))
        return xstrdup(arg);

    if (S_ISDIR(st.st_mode)) {
        char path[PATH_MAX];
        snprintf(path, sizeof(path), "%s/model.qnm", arg);
        if (stat(path, &st) != 0 || !S_ISREG(st.st_mode))
            fatal("tidak ada model.qnm di direktori '%s'", arg);
        return xstrdup(path);
    }

    fatal("'%s' bukan berkas .qnm atau direktori model", arg);
    return NULL;
#endif
}

/* â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
 *  EMBEDDING E5 DI RUNTIME Q4M
 *  â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â• */
static const float *e5_f32(const char *name, uint32_t need) {
    Tensor *t = find_tensor(name);
    if (!t || strcmp(t->dtype, "F32") || t->n_elems < need)
        fatal("tensor F32 '%s' tidak ditemukan di model E5 .qnm", name);
    return (const float *)tensor_data(t);
}

static void e5_row(const Tensor *t, uint64_t row, uint32_t ncol, float *out) {
    if (t->mode == T_RAW) {
        memcpy(out, tensor_data(t) + (size_t)row * ncol * sizeof(float),
               (size_t)ncol * sizeof(float));
        return;
    }
    if (t->mode == T_FP4_SPLIT2 || t->mode == T_FP8_SPLIT2 || t->mode == T_SPLIT4) {
        tensor_row_f32(t, (uint32_t)row, ncol, out);
        return;
    }
    if (t->mode != T_QNM || t->bits != 4 || t->blok != 32 ||
        t->block_bytes != 18)
        fatal("tensor '%s' bukan Q4M blok-32", t->name);
    uint64_t b0 = row * (uint64_t)ncol / (uint64_t)t->blok;
    const uint8_t *base = tensor_data(t) + b0 * (uint64_t)t->block_bytes;
    uint32_t nb = ncol / (uint32_t)t->blok;
    for (uint32_t b = 0; b < nb; b++)
        qnm_deq_q4_block(base + (size_t)b * t->block_bytes, out + b * t->blok);
}

static void e5_ln(const float *x, const float *w, const float *b,
                  float *out, int n, float eps) {
    float mean = 0.0f, var = 0.0f;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= (float)n;
    for (int i = 0; i < n; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    var /= (float)n;
    float inv = 1.0f / sqrtf(var + eps);
    for (int i = 0; i < n; i++)
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
}

static void e5_linear(const Tensor *w, const float *b, const float *x,
                      float *y, uint32_t rows, uint32_t ncol) {
    matvec(w, x, y, rows, ncol);
    if (b) for (uint32_t i = 0; i < rows; i++) y[i] += b[i];
}

static void e5_forward(const char *prefix, const char *text,
                       const char *tokens_csv, float *out, int *outn) {
    const int H = g_cfg.n_embd;
    const int HD = g_cfg.head_dim;
    const int NH = g_cfg.n_head;
    const int FF = g_cfg.n_ff;
    const int N = g_cfg.n_ctx;

    IdVec ids;
    idvec_init(&ids);
    if (tokens_csv && *tokens_csv) {
        /* Tokenizer HF sudah menyertakan <s>/<s>, pakai apa adanya. */
        const char *p = tokens_csv;
        while (*p) {
            while (*p == ' ' || *p == ',') p++;
            if (!*p) break;
            char *end = NULL;
            long id = strtol(p, &end, 10);
            if (end == p) break;
            if (id >= 0 && id < g_cfg.n_vocab) idvec_push(&ids, (int)id);
            p = end;
        }
    } else {
        idvec_push(&ids, g_cfg.bos);
        if (prefix && *prefix) tokenize_text(prefix, strlen(prefix), &ids);
        if (text && *text) tokenize_text(text, strlen(text), &ids);
        idvec_push(&ids, g_cfg.eos[0]);
    }
    if ((int)ids.n > N) ids.n = (size_t)N;
    int T = (int)ids.n;

    float *h  = xmalloc((size_t)T * H * sizeof(float));
    float *q  = xmalloc((size_t)T * H * sizeof(float));
    float *k  = xmalloc((size_t)T * H * sizeof(float));
    float *v  = xmalloc((size_t)T * H * sizeof(float));
    float *ln = xmalloc((size_t)H * sizeof(float));
    float *tmp = xmalloc((size_t)(FF > H ? FF : H) * sizeof(float));
    float *ctx = xmalloc((size_t)H * sizeof(float));

    Tensor *te = require_tensor("embeddings.token");
    Tensor *pe = require_tensor("embeddings.position");
    const float *enw = e5_f32("embeddings.norm.w", H);
    const float *enb = e5_f32("embeddings.norm.b", H);
    const float *ett = e5_f32("embeddings.token_type", H);

    for (int t = 0; t < T; t++) {
        e5_row(te, (uint64_t)ids.v[t], (uint32_t)H, h + (size_t)t * H);
        float pos[4096];
        e5_row(pe, (uint64_t)t, (uint32_t)H, pos);
        for (int j = 0; j < H; j++) h[(size_t)t * H + j] += pos[j] + ett[j];
        e5_ln(h + (size_t)t * H, enw, enb, h + (size_t)t * H, H, 1e-12f);
    }

    for (int l = 0; l < g_cfg.n_layer; l++) {
        char nm[128];
        Tensor *wq, *wk, *wv, *wo, *wu, *wd;
        const float *bq, *bk, *bv, *bo, *bu, *bd;
        const float *ln1w, *ln1b, *ln2w, *ln2b;

#define LT(field, name) snprintf(nm, sizeof(nm), "L%d." name, l)
        LT(0, "q.w"); wq = require_tensor(nm);
        LT(0, "q.b"); bq = e5_f32(nm, H);
        LT(0, "k.w"); wk = require_tensor(nm);
        LT(0, "k.b"); bk = e5_f32(nm, H);
        LT(0, "v.w"); wv = require_tensor(nm);
        LT(0, "v.b"); bv = e5_f32(nm, H);
        LT(0, "o.w"); wo = require_tensor(nm);
        LT(0, "o.b"); bo = e5_f32(nm, H);
        LT(0, "ln1.w"); ln1w = e5_f32(nm, H);
        LT(0, "ln1.b"); ln1b = e5_f32(nm, H);
        LT(0, "ln2.w"); ln2w = e5_f32(nm, H);
        LT(0, "ln2.b"); ln2b = e5_f32(nm, H);
        LT(0, "up.w"); wu = require_tensor(nm);
        LT(0, "up.b"); bu = e5_f32(nm, FF);
        LT(0, "down.w"); wd = require_tensor(nm);
        LT(0, "down.b"); bd = e5_f32(nm, H);
#undef LT

        /* BERT/E5: attention menerima hidden state langsung (tanpa pre-LN). */
        for (int t = 0; t < T; t++) {
            const float *xt = h + (size_t)t * H;
            e5_linear(wq, bq, xt, q + (size_t)t * H, H, H);
            e5_linear(wk, bk, xt, k + (size_t)t * H, H, H);
            e5_linear(wv, bv, xt, v + (size_t)t * H, H, H);
        }

        /* Attention penuh (bidirectional) dengan softmax per head. */
        for (int t = 0; t < T; t++) {
            for (int head = 0; head < NH; head++) {
                int off = head * HD;
                float mx = -1e30f;
                float *sc = xmalloc((size_t)T * sizeof(float));
                for (int s = 0; s < T; s++) {
                    float dot = 0.0f;
                    const float *qt = q + (size_t)t * H + off;
                    const float *ks = k + (size_t)s * H + off;
                    for (int j = 0; j < HD; j++) dot += qt[j] * ks[j];
                    sc[s] = dot * g_cfg.attn_scale;
                    if (sc[s] > mx) mx = sc[s];
                }
                float sum = 0.0f;
                for (int s = 0; s < T; s++) {
                    sc[s] = expf(sc[s] - mx);
                    sum += sc[s];
                }
                for (int s = 0; s < T; s++) sc[s] /= sum;
                for (int j = 0; j < HD; j++) {
                    float acc = 0.0f;
                    for (int s = 0; s < T; s++)
                        acc += sc[s] * v[(size_t)s * H + off + j];
                    ctx[off + j] = acc;
                }
                free(sc);
            }
            float *ht = h + (size_t)t * H;
            e5_linear(wo, bo, ctx, tmp, H, H);
            for (int j = 0; j < H; j++) ht[j] += tmp[j];
            /* Post-LN: LayerNorm setelah residual attention. */
            e5_ln(ht, ln1w, ln1b, ln, H, 1e-12f);
            memcpy(ht, ln, (size_t)H * sizeof(float));
        }

        /* Feed-forward dengan post-LN setelah residual. */
        for (int t = 0; t < T; t++) {
            float *ht = h + (size_t)t * H;
            e5_linear(wu, bu, ht, tmp, FF, H);
            for (int j = 0; j < FF; j++) tmp[j] = qnm_gelu_tanh(tmp[j]);
            e5_linear(wd, bd, tmp, ctx, H, FF);
            for (int j = 0; j < H; j++) ht[j] += ctx[j];
            e5_ln(ht, ln2w, ln2b, ln, H, 1e-12f);
            memcpy(ht, ln, (size_t)H * sizeof(float));
        }
    }

    /* Mean pooling + normalisasi ( SentenceTransformer normalize_embeddings ). */
    for (int j = 0; j < H; j++) {
        float s = 0.0f;
        for (int t = 0; t < T; t++) s += h[(size_t)t * H + j];
        out[j] = s / (float)T;
    }
    float norm = 0.0f;
    for (int j = 0; j < H; j++) norm += out[j] * out[j];
    norm = sqrtf(norm);
    if (norm > 1e-8f) for (int j = 0; j < H; j++) out[j] /= norm;

    idvec_free(&ids);
    free(h); free(q); free(k); free(v); free(ln); free(tmp); free(ctx);
    *outn = H;
}

static void e5_print_vec(const float *v, int n) {
    putchar('[');
    for (int i = 0; i < n; i++) {
        if (i) putchar(',');
        printf("%.7g", v[i]);
    }
    printf("]\n");
}

/* ── RAG: indeks embedding + retrieval (mode embed Gemma) ───────────────
 * Format berkas indeks "QMRAG1": [magic 6][u32 dim][u32 nchunks], lalu per
 * chunk [u32 len sumber][sumber][u32 len teks][teks][vektor f32 x dim].
 * Vektor tersimpan sudah ternormalisasi L2 dari forward embed. Prefix
 * tugas mengikuti config_sentence_transformers model embedding.
 */
#ifndef _WIN32
#include <dirent.h>
#endif

typedef struct {
    char  *source;
    char  *text;
    float *vec;
} RagChunk;

static RagChunk *g_rag_chunks = NULL;
static int       g_rag_n = 0, g_rag_cap = 0;
/* g_rag_context dideklarasikan di atas (dipakai chat_append_user). */

static const char *RAG_DOC_PREFIX = "title: none | text: ";
static const char *RAG_QUERY_PREFIX = "task: search result | query: ";
#define RAG_CHUNK_CHARS 800
#define RAG_PARAGRAPH_MAX 900

static unsigned char *rag_read_bytes(const char *path, size_t *out_n) {
    FILE *f = fopen(path, "rb");
    if (!f) fatal("gagal membuka '%s'", path);
    if (fseek(f, 0, SEEK_END) != 0) fatal("gagal membaca '%s'", path);
    long sz = ftell(f);
    if (sz < 0) fatal("gagal membaca '%s'", path);
    rewind(f);
    unsigned char *buf = xmalloc((size_t)sz + 1);
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz)
        fatal("gagal membaca '%s'", path);
    fclose(f);
    buf[sz] = 0;
    *out_n = (size_t)sz;
    return buf;
}

static int rag_ext_is_doc(const char *name) {
    const char *dot = strrchr(name, '.');
    const char *exts[] = {".txt", ".md", ".markdown"};
    if (!dot) return 0;
    for (size_t i = 0; i < sizeof(exts) / sizeof(exts[0]); i++) {
        const char *a = dot, *b = exts[i];
        while (*a && *b) {
            char ca = *a++, cb = *b++;
            if (ca >= 'A' && ca <= 'Z') ca = (char)(ca - 'A' + 'a');
            if (ca != cb) break;
            if (!*a && !*b) return 1;
        }
    }
    return 0;
}

static void rag_push_path(char ***arr, int *n, int *cap, const char *path) {
    if (*n >= *cap) {
        *cap = *cap ? *cap * 2 : 16;
        *arr = realloc(*arr, (size_t)*cap * sizeof(char *));
        if (!*arr) fatal("kehabisan memori");
    }
    (*arr)[(*n)++] = xstrdup(path);
}

static int rag_path_cmp(const void *a, const void *b) {
    return strcmp(*(char *const *)a, *(char *const *)b);
}

static void rag_collect_paths(const char *path, char ***arr, int *n, int *cap) {
    struct stat st;
    if (stat(path, &st) != 0) fatal("path RAG tidak ditemukan: '%s'", path);
    if (S_ISREG(st.st_mode)) {
        rag_push_path(arr, n, cap, path);
        return;
    }
    if (!S_ISDIR(st.st_mode)) return;
#ifdef _WIN32
    {
        char pat[4096];
        snprintf(pat, sizeof(pat), "%s\\*", path);
        WIN32_FIND_DATAA fd;
        HANDLE h = FindFirstFileA(pat, &fd);
        if (h == INVALID_HANDLE_VALUE) return;
        do {
            if (!strcmp(fd.cFileName, ".") || !strcmp(fd.cFileName, "..")) continue;
            if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
            if (!rag_ext_is_doc(fd.cFileName)) continue;
            char full[4096];
            size_t ln = strlen(path);
            if (ln && (path[ln - 1] == '\\' || path[ln - 1] == '/'))
                snprintf(full, sizeof(full), "%s%s", path, fd.cFileName);
            else
                snprintf(full, sizeof(full), "%s\\%s", path, fd.cFileName);
            rag_push_path(arr, n, cap, full);
        } while (FindNextFileA(h, &fd));
        FindClose(h);
    }
#else
    {
        DIR *d = opendir(path);
        if (!d) return;
        struct dirent *de;
        while ((de = readdir(d)) != NULL) {
            if (!rag_ext_is_doc(de->d_name)) continue;
            char full[4096];
            size_t ln = strlen(path);
            if (ln && path[ln - 1] == '/')
                snprintf(full, sizeof(full), "%s%s", path, de->d_name);
            else
                snprintf(full, sizeof(full), "%s/%s", path, de->d_name);
            rag_push_path(arr, n, cap, full);
        }
        closedir(d);
    }
#endif
}

static void rag_push_chunk(const char *source, const char *text, size_t len) {
    if (g_rag_n >= g_rag_cap) {
        g_rag_cap = g_rag_cap ? g_rag_cap * 2 : 64;
        g_rag_chunks = realloc(g_rag_chunks, (size_t)g_rag_cap * sizeof(RagChunk));
        if (!g_rag_chunks) fatal("kehabisan memori");
    }
    RagChunk *c = &g_rag_chunks[g_rag_n++];
    c->source = xstrdup(source);
    c->text = xmalloc(len + 1);
    memcpy(c->text, text, len);
    c->text[len] = 0;
    c->vec = NULL;
}

static void rag_flush_acc(const char *source, StrBuf *acc) {
    if (acc->s && acc->n) rag_push_chunk(source, acc->s, acc->n);
    acc->n = 0;
    if (acc->s) acc->s[0] = 0;
}

static void rag_chunk_content(const char *source, char *content) {
    /* Normalisasi CRLF -> LF in-place. */
    {
        char *r = content, *w = content;
        while (*r) {
            if (*r == '\r') { *w++ = '\n'; r++; if (*r == '\n') r++; }
            else *w++ = *r++;
        }
        *w = 0;
    }
    size_t len = strlen(content);
    StrBuf acc;
    sb_init(&acc);
    size_t i = 0;
    while (i < len) {
        while (i < len && (content[i] == '\n' || content[i] == ' ' || content[i] == '\t')) i++;
        if (i >= len) break;
        size_t pend = i;
        while (pend + 1 < len && !(content[pend] == '\n' && content[pend + 1] == '\n')) pend++;
        pend = (pend + 1 < len) ? pend : len;
        size_t plen = pend - i;
        if (plen > RAG_PARAGRAPH_MAX) {
            rag_flush_acc(source, &acc);
            size_t s = i;
            while (s < pend) {
                size_t e = s + RAG_PARAGRAPH_MAX;
                if (e > pend) e = pend;
                while (e > s && e < pend && ((unsigned char)content[e] & 0xC0) == 0x80) e--;
                if (e == s) e = s + RAG_PARAGRAPH_MAX < pend ? s + RAG_PARAGRAPH_MAX : pend;
                rag_push_chunk(source, content + s, e - s);
                if (e >= pend) break;
                s = e > s + 150 ? e - 150 : e;
                while (s < e && ((unsigned char)content[s] & 0xC0) == 0x80) s++;
            }
        } else {
            if (acc.n && acc.n + 2 + plen > RAG_CHUNK_CHARS)
                rag_flush_acc(source, &acc);
            if (acc.n) sb_append(&acc, "\n\n");
            sb_append_n(&acc, content + i, plen);
        }
        i = pend;
    }
    rag_flush_acc(source, &acc);
    sb_free(&acc);
}

static void rag_build_index(const char *path) {
    char **paths = NULL;
    int n = 0, cap = 0;
    rag_collect_paths(path, &paths, &n, &cap);
    if (!n) fatal("tidak ada dokumen .txt/.md di '%s'", path);
    qsort(paths, (size_t)n, sizeof(char *), rag_path_cmp);
    for (int i = 0; i < n; i++) {
        size_t sz = 0;
        unsigned char *raw = rag_read_bytes(paths[i], &sz);
        rag_chunk_content(paths[i], (char *)raw);
        free(raw);
        free(paths[i]);
    }
    free(paths);
    int dim = g_embed_out_dim;
    for (int i = 0; i < g_rag_n; i++) {
        g_rag_chunks[i].vec = xmalloc((size_t)dim * sizeof(float));
        gemma_embed_text(RAG_DOC_PREFIX, g_rag_chunks[i].text, g_rag_chunks[i].vec);
    }
    fprintf(stderr, "[rag] %d chunk dari %d berkas diindeks\n", g_rag_n, n);
}

static void rag_save_index(const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) fatal("gagal menulis indeks RAG '%s'", path);
    uint32_t dim = (uint32_t)g_embed_out_dim, n = (uint32_t)g_rag_n;
    fwrite("QMRAG1", 1, 6, f);
    fwrite(&dim, 4, 1, f);
    fwrite(&n, 4, 1, f);
    for (int i = 0; i < g_rag_n; i++) {
        uint32_t sl = (uint32_t)strlen(g_rag_chunks[i].source);
        uint32_t tl = (uint32_t)strlen(g_rag_chunks[i].text);
        fwrite(&sl, 4, 1, f); fwrite(g_rag_chunks[i].source, 1, sl, f);
        fwrite(&tl, 4, 1, f); fwrite(g_rag_chunks[i].text, 1, tl, f);
        fwrite(g_rag_chunks[i].vec, sizeof(float), dim, f);
    }
    fclose(f);
}

static uint32_t rag_rd_u32(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void rag_load_index(const char *path) {
    size_t sz = 0;
    unsigned char *buf = rag_read_bytes(path, &sz);
    if (sz < 14 || memcmp(buf, "QMRAG1", 6)) fatal("berkas indeks RAG tidak valid: '%s'", path);
    uint32_t dim = rag_rd_u32(buf + 6), n = rag_rd_u32(buf + 10);
    if ((int)dim != g_embed_out_dim)
        fatal("dimensi indeks RAG (%u) != dimensi model (%d)", dim, g_embed_out_dim);
    size_t off = 14;
    for (uint32_t i = 0; i < n; i++) {
        if (off + 4 > sz) fatal("indeks RAG terpotong");
        uint32_t sl = rag_rd_u32(buf + off); off += 4;
        if (off + sl + 4 > sz) fatal("indeks RAG terpotong");
        char *source = xmalloc((size_t)sl + 1);
        memcpy(source, buf + off, sl); source[sl] = 0; off += sl;
        uint32_t tl = rag_rd_u32(buf + off); off += 4;
        if (off + tl + (size_t)dim * sizeof(float) > sz) fatal("indeks RAG terpotong");
        char *text = xmalloc((size_t)tl + 1);
        memcpy(text, buf + off, tl); text[tl] = 0; off += tl;
        float *vec = xmalloc((size_t)dim * sizeof(float));
        memcpy(vec, buf + off, (size_t)dim * sizeof(float)); off += (size_t)dim * sizeof(float);
        if (g_rag_n >= g_rag_cap) {
            g_rag_cap = g_rag_cap ? g_rag_cap * 2 : 64;
            g_rag_chunks = realloc(g_rag_chunks, (size_t)g_rag_cap * sizeof(RagChunk));
            if (!g_rag_chunks) fatal("kehabisan memori");
        }
        g_rag_chunks[g_rag_n].source = source;
        g_rag_chunks[g_rag_n].text = text;
        g_rag_chunks[g_rag_n].vec = vec;
        g_rag_n++;
    }
    free(buf);
    fprintf(stderr, "[rag] indeks dimuat: %d chunk\n", g_rag_n);
}

typedef struct { float score; int idx; } RagHit;
static int rag_hit_cmp(const void *a, const void *b) {
    float d = ((const RagHit *)b)->score - ((const RagHit *)a)->score;
    return d > 0 ? 1 : d < 0 ? -1 : 0;
}

static int rag_retrieve(const char *query, int topk, RagHit **out_hits) {
    int dim = g_embed_out_dim;
    float *qv = xmalloc((size_t)dim * sizeof(float));
    gemma_embed_text(RAG_QUERY_PREFIX, query, qv);
    RagHit *hits = xmalloc((size_t)(g_rag_n ? g_rag_n : 1) * sizeof(RagHit));
    for (int i = 0; i < g_rag_n; i++) {
        float s = 0.0f;
        for (int d = 0; d < dim; d++) s += qv[d] * g_rag_chunks[i].vec[d];
        hits[i].score = s;
        hits[i].idx = i;
    }
    free(qv);
    qsort(hits, (size_t)g_rag_n, sizeof(RagHit), rag_hit_cmp);
    if (topk > g_rag_n) topk = g_rag_n;
    *out_hits = hits;
    return topk;
}

static int gemma_embed_run(const Args *a) {
    if (!g_embed_gemma)
        fatal("model '%s' bukan EmbeddingGemma2 .qnm", a->model_path);
    int dim = g_embed_out_dim;
    float *out = xmalloc((size_t)dim * sizeof(float));
    int topk = a->rag_topk > 0 ? a->rag_topk : 4;

    if (a->rag_build) {
        if (!a->rag_out) fatal("--rag-build wajib disertai --rag-out FILE");
        rag_build_index(a->rag_build);
        rag_save_index(a->rag_out);
        fprintf(stderr, "[rag] indeks tersimpan: %s\n", a->rag_out);
        free(out);
        return 0;
    }

    if (a->rag_query) {
        rag_load_index(a->rag_query);
        RagHit *hits = NULL;
        int nh = rag_retrieve(a->embed_text ? a->embed_text : "", topk, &hits);
        StrBuf ctx;
        sb_init(&ctx);
        sb_append(&ctx, "[Dokumen relevan]\n");
        for (int i = 0; i < nh; i++) {
            RagChunk *c = &g_rag_chunks[hits[i].idx];
            printf("[rag] skor=%.4f sumber=%s\n%s\n---\n", hits[i].score, c->source, c->text);
            sb_append(&ctx, "\n[sumber: ");
            sb_append(&ctx, c->source);
            sb_append(&ctx, "]\n");
            sb_append(&ctx, c->text);
            sb_append(&ctx, "\n");
        }
        if (a->rag_out_context) {
            FILE *f = fopen(a->rag_out_context, "wb");
            if (!f) fatal("gagal menulis konteks RAG '%s'", a->rag_out_context);
            if (ctx.s) fwrite(ctx.s, 1, ctx.n, f);
            fclose(f);
            fprintf(stderr, "[rag] konteks tersimpan: %s\n", a->rag_out_context);
        }
        sb_free(&ctx);
        free(hits);
        free(out);
        return 0;
    }

    if (a->embed_file) {
        FILE *f = fopen(a->embed_file, "rb");
        if (!f) fatal("gagal membuka --embed-file '%s'", a->embed_file);
        char *line = NULL;
        size_t cap = 0;
        ptrdiff_t len;
#ifdef _WIN32
        while ((len = witi_getline(&line, &cap, f)) >= 0) {
#else
        while ((len = getline(&line, &cap, f)) >= 0) {
#endif
            while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r'))
                line[--len] = '\0';
            if (!len) continue;
            char *t1 = strchr(line, '\t');
            char *t2 = t1 ? strchr(t1 + 1, '\t') : NULL;
            const char *prefix = a->embed_prefix ? a->embed_prefix : "";
            const char *text = line;
            if (t2) { *t1 = '\0'; *t2 = '\0'; prefix = line; text = t2 + 1; }
            else if (t1) { *t1 = '\0'; prefix = line; text = t1 + 1; }
            gemma_embed_text(prefix, text, out);
            e5_print_vec(out, dim);
        }
        free(line);
        fclose(f);
    } else {
        gemma_embed_text(a->embed_prefix ? a->embed_prefix : "",
                         a->embed_text ? a->embed_text : "", out);
        e5_print_vec(out, dim);
    }
    free(out);
    return 0;
}

static int e5_embed_run(const Args *a) {
    if (!g_e5)
        fatal("model '%s' bukan encoder E5 .qnm", a->model_path);
    float *out = xmalloc((size_t)g_cfg.n_embd * sizeof(float));
    int n = 0;

    if (a->embed_file) {
        FILE *f = fopen(a->embed_file, "rb");
        if (!f) fatal("gagal membuka --embed-file '%s'", a->embed_file);
        char *line = NULL;
        size_t cap = 0;
        ptrdiff_t len;
#ifdef _WIN32
        while ((len = witi_getline(&line, &cap, f)) >= 0) {
#else
        while ((len = getline(&line, &cap, f)) >= 0) {
#endif
            while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r'))
                line[--len] = '\0';
            if (!len) continue;
            char *t1 = strchr(line, '\t');
            char *t2 = t1 ? strchr(t1 + 1, '\t') : NULL;
            const char *prefix = a->embed_prefix ? a->embed_prefix : "";
            const char *tokens = a->token_ids;
            const char *text = line;
            if (t2) {
                *t1 = '\0'; *t2 = '\0';
                prefix = line; tokens = t1 + 1; text = t2 + 1;
            } else if (t1) {
                *t1 = '\0';
                prefix = line; text = t1 + 1;
            }
            e5_forward(prefix, text, tokens, out, &n);
            e5_print_vec(out, n);
        }
        free(line);
        fclose(f);
    } else {
        e5_forward(a->embed_prefix ? a->embed_prefix : "",
                   a->embed_text ? a->embed_text : "",
                   a->token_ids, out, &n);
        e5_print_vec(out, n);
    }
    free(out);
    return 0;
}

/* ════════════════════════════════════════════════════════════════════════
 *  API DLL — dipakai WinUI 3 melalui P/Invoke
 * ════════════════════════════════════════════════════════════════════════ */

static void engine_copy_err(char *err, int err_cap) {
    if (err && err_cap > 0)
        snprintf(err, (size_t)err_cap, "%s", g_engine_err);
}

static void engine_free_runtime(void) {
    pool_shutdown();

    for (int l = 0; l < g_cfg.n_layer && l < MAX_LAYERS; l++) {
        free(g_layers[l].in_w);
        free(g_layers[l].post_attn_w);
        free(g_layers[l].pre_ff_w);
        free(g_layers[l].post_ff_w);
        free(g_layers[l].q_norm_w);
        free(g_layers[l].k_norm_w);
        g_layers[l].in_w = g_layers[l].post_attn_w = NULL;
        g_layers[l].pre_ff_w = g_layers[l].post_ff_w = NULL;
        g_layers[l].q_norm_w = g_layers[l].k_norm_w = NULL;
    }
    free(g_final_w);  g_final_w = NULL;
    free(g_emb_row);  g_emb_row = NULL;

    free(g_run.x);        free(g_run.normed);   free(g_run.proj);
    free(g_run.q);        free(g_run.k);        free(g_run.v);
    free(g_run.attn);     free(g_run.ff);       free(g_run.logits);
    free(g_run.scores);   free(g_run.k_cache);  free(g_run.v_cache);
    free(g_run.inv_f);    free(g_run.inv_l);
    free(g_run.rope_cos_f); free(g_run.rope_sin_f);
    free(g_run.rope_cos_l); free(g_run.rope_sin_l);
    memset(&g_run, 0, sizeof(g_run));

    q16_free();
    q8_free();
    free(g_sample_buf); g_sample_buf = NULL;
    free(g_seen);       g_seen = NULL;

    idvec_free(&g_chat.hist);
    free(g_chat.turn_start);
    g_chat.turn_start = NULL;
    g_chat.n_turn = g_chat.cap_turn = 0;
    g_chat.n_past = 0;

    free(g_system); g_system = NULL;

    free(g_pieces);     g_pieces = NULL;  g_n_pieces = 0;
    free(g_hash);       g_hash = NULL;
    free(g_atomic);     g_atomic = NULL;
    free(g_is_special); g_is_special = NULL;
    free(g_atomic_len); g_atomic_len = NULL;
    free(g_stop_flag);  g_stop_flag = NULL;
    free(g_disallow);   g_disallow = NULL;

    for (int i = 0; i < g_ntensors; i++) {
        free(g_tensors[i].dr9_chunks);
        free(g_tensors[i].dr9_row_c0);
        free(g_tensors[i].dr9_row_q2);
        g_tensors[i].dr9_chunks = NULL;
        g_tensors[i].dr9_row_c0 = NULL;
        g_tensors[i].dr9_row_q2 = NULL;
    }
    g_ntensors = 0;

    qnm_mmap_tutup(&g_model.mm);
    memset(&g_model, 0, sizeof(g_model));

    g_token_cb = NULL;
    g_token_ud = NULL;
    g_engine_ready = 0;
}

int QNM_CALL qnm_engine_init(const qnm_engine_options *o,
                             char *err, int err_cap) {
    if (!o || !o->model_path || !*o->model_path) {
        engine_set_err("model_path wajib diisi");
        engine_copy_err(err, err_cap);
        return -1;
    }
    if (g_engine_ready) {
        engine_set_err("engine sudah diinisialisasi");
        engine_copy_err(err, err_cap);
        return -1;
    }

    g_engine_err[0] = 0;
    g_engine_info[0] = 0;
    g_token_cb = NULL;
    g_token_ud = NULL;
    g_cancel_req = 0;
    g_engine_guard = 1;

    if (setjmp(g_engine_jmp) != 0) {
        g_engine_guard = 0;
        engine_free_runtime();
        engine_copy_err(err, err_cap);
        return -1;
    }

    set_default_threads(o->threads > MAX_THREADS ? MAX_THREADS : o->threads);
    pool_init(g_nthreads);

    model_load(o->model_path);
    config_load((const char *)g_model.config, g_model.config_n, o->ctx);
    qnm_gelu_init();
    tokenizer_load(g_model.tok_model, g_model.tok_n,
                   g_model.tok_cfg, g_model.tokcfg_n);
    weights_load();
    run_init();

    g_sampler.temp = o->temp;
    g_sampler.top_k = o->top_k;
    g_sampler.top_p = o->top_p;
    g_sampler.rep_penalty = o->rep_penalty;
    g_sampler.rep_window = o->rep_window;
    {
        unsigned int seed = o->seed ? o->seed : (unsigned int)time(NULL);
        sampler_init((int)seed);
        attention_rng_init((int)seed);
    }

    g_exact_mode = o->exact ? 1 : 0;
    g_act_q8 = o->act_q8 ? 1 : 0;
    g_system = (o->system && *o->system) ? xstrdup(o->system) : NULL;
    chat_reset();

    snprintf(g_engine_info, sizeof(g_engine_info),
             "layers=%d dim=%d heads=%d kv=%d vocab=%d ctx=%d threads=%d",
             g_cfg.n_layer, g_cfg.n_embd, g_cfg.n_head, g_cfg.n_kv,
             g_cfg.n_vocab, g_cfg.n_ctx, g_nthreads);

    g_engine_ready = 1;
    g_engine_guard = 0;
    engine_copy_err(err, err_cap);
    return 0;
}

void QNM_CALL qnm_engine_shutdown(void) {
    if (!g_engine_ready && !g_model.mm.ok) return;
    g_cancel_req = 1;
    engine_free_runtime();
}

int QNM_CALL qnm_engine_generate(const char *prompt_utf8, int max_new,
                                 qnm_token_cb on_token, void *user,
                                 qnm_engine_stats *stats,
                                 char *err, int err_cap) {
    if (!g_engine_ready) {
        engine_set_err("engine belum diinisialisasi");
        engine_copy_err(err, err_cap);
        return -1;
    }
    if (!prompt_utf8) {
        engine_set_err("prompt tidak boleh NULL");
        engine_copy_err(err, err_cap);
        return -1;
    }
    if (stats) memset(stats, 0, sizeof(*stats));

    g_engine_err[0] = 0;
    g_token_cb = on_token;
    g_token_ud = user;
    g_cancel_req = 0;
    g_engine_guard = 1;

    if (setjmp(g_engine_jmp) != 0) {
        g_engine_guard = 0;
        g_token_cb = NULL;
        g_token_ud = NULL;
        if (stats) stats->stop_reason = QNM_STOP_ERROR;
        engine_copy_err(err, err_cap);
        return -1;
    }

    if (!chat_append_user(prompt_utf8, max_new, 0)) {
        g_engine_guard = 0;
        g_token_cb = NULL;
        g_token_ud = NULL;
        engine_set_err("prompt terlalu panjang untuk ukuran konteks");
        if (stats) stats->stop_reason = QNM_STOP_ERROR;
        engine_copy_err(err, err_cap);
        return -1;
    }

    chat_generate(max_new, 0, stats);

    g_engine_guard = 0;
    g_token_cb = NULL;
    g_token_ud = NULL;
    engine_copy_err(err, err_cap);
    return 0;
}

void QNM_CALL qnm_engine_cancel(void) {
    g_cancel_req = 1;
}

void QNM_CALL qnm_engine_reset(void) {
    if (!g_engine_ready) return;
    g_cancel_req = 0;
    chat_reset();
}

int QNM_CALL qnm_engine_set_options(const qnm_engine_options *o,
                                    char *err, int err_cap) {
    if (!g_engine_ready || !o) {
        engine_set_err("engine belum diinisialisasi");
        engine_copy_err(err, err_cap);
        return -1;
    }
    g_sampler.temp = o->temp;
    g_sampler.top_k = o->top_k;
    g_sampler.top_p = o->top_p;
    g_sampler.rep_penalty = o->rep_penalty;
    g_sampler.rep_window = o->rep_window;
    g_exact_mode = o->exact ? 1 : 0;
    g_act_q8 = o->act_q8 ? 1 : 0;
    if (o->system) {
        free(g_system);
        g_system = *o->system ? xstrdup(o->system) : NULL;
    }
    engine_copy_err(err, err_cap);
    return 0;
}

void QNM_CALL qnm_engine_set_log_callback(qnm_log_cb cb, void *user) {
    g_log_cb = cb;
    g_log_ud = user;
}

const char *QNM_CALL qnm_engine_info(void) {
    return g_engine_info;
}

#ifndef QNM_NO_MAIN
/* Keluaran tokenizer sudah UTF-8. Paksa konsol Windows membaca UTF-8 juga,
 * supaya karakter non-ASCII bukan digit tidak berubah jadi mojibake CP437. */
static void setup_console_utf8(void) {
#ifdef _WIN32
    SetConsoleCP(CP_UTF8);
    SetConsoleOutputCP(CP_UTF8);
#endif
}

/* Banner aplikasi: lisensi + status awal (ditampilkan saat aplikasi dijalankan). */
static void print_banner(const char *model_upper) {
    printf("SYSTEM CHAT INTERFACE RIIL AKTIF UNTUK (Model: %s) QNM 4BIT WITI AI POKDARTIK\n",
           model_upper);
    printf("Hak Cipta (c) 2026 oleh Tim Riset Independent Rekayasa AI POKDARTIK\n");
    printf("Perangkat lunak inti ini dilisensikan khusus untuk penggunaan NON-KOMERSIAL,\n");
    printf("pendidikan, riset, dan peninjauan ilmiah (peer-review). Pengguna diizinkan\n");
    printf("untuk mengunduh, menjalankan, dan membagikan kode ini dengan tetap mencantumkan\n");
    printf("kredit/atribusi kepada POKDARTIK. Dilarang keras menggunakannya untuk tujuan komersial.\n");
}

int main(int argc, char **argv) {
    setup_console_utf8();
    Args args;
    args_parse(argc, argv, &args);
    g_attention_mode = args.attention;
    g_stream = args.stream;

    const char *exact = getenv("QNM_CHAT_EXACT");
    g_exact_mode = exact && *exact && strcmp(exact, "0") != 0;
    const char *act = getenv("QNM_CHAT_ACT");
    g_act_q8 = act && !strcmp(act, "q8");

    char *model_path = resolve_model_path(args.model_path);
    args.model_path = model_path;

    set_default_threads(args.threads);
    pool_init(g_nthreads);

    /* Muat container .qnm lebih dulu: config + tokenizer ada di metadata. */
    model_load(model_path);
    config_load((const char *)g_model.config, g_model.config_n, args.ctx);
    print_banner(g_model_type);
    qnm_gelu_init();
    tokenizer_load(g_model.tok_model, g_model.tok_n,
                   g_model.tok_cfg, g_model.tokcfg_n);

    if ((args.rag_build || args.rag_query) && !g_embed_gemma)
        fatal("--rag-build/--rag-query hanya untuk model embedding "
              "(EmbeddingGemma2 .qnm)");

    if (g_embed_gemma) {
        /* Satu runtime: model embedding Gemma langsung ke mode embed/RAG. */
        weights_load();
        if (g_cfg.n_ctx > GEMMA_EMBED_MAX_TOKENS) g_cfg.n_ctx = GEMMA_EMBED_MAX_TOKENS;
        run_init();
        return gemma_embed_run(&args);
    }

    if (g_e5 || args.embed_mode) {
        /* Encoder E5: jalur embedding Q4M, bukan chat Gemma. */
        return e5_embed_run(&args);
    }

    weights_load();
    run_init();

    if (args.rag_context) {
        size_t cn = 0;
        unsigned char *raw = rag_read_bytes(args.rag_context, &cn);
        g_rag_context = (char *)raw;
        fprintf(stderr, "[rag] konteks %zu byte dimuat\n", cn);
    }

    g_sampler.temp = args.temp;
    g_sampler.top_k = args.top_k;
    g_sampler.top_p = args.top_p;
    g_sampler.rep_penalty = args.rep_penalty;
    g_sampler.rep_window = args.rep_window;
    sampler_init(args.seed);
    attention_rng_init(args.seed);

    g_system = args.system && *args.system ? xstrdup(args.system) : NULL;
    chat_reset();

    if (args.verbose || witi_isatty(2)) print_info(&args);

    if (args.has_prompt) {
        do_oneshot(&args);
    } else {
        do_interactive(&args);
    }

    return 0;
}
#endif /* QNM_NO_MAIN */