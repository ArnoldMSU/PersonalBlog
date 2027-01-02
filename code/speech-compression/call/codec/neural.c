/* See neural.h. */
#include "neural.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "fft.h"
#include "network.h"
#include "pulses.h"

#define MAX_N 480
#define STEPS 20 /* of 1 ms per frame */
#define ORDER 16 /* of the synthesis filter */
#define PRE 0.85 /* pre-emphasis */

int neural_noise = 1;

typedef struct {
    int parts, sizes[4];
    float *books[4];
} Book;

typedef struct {
    Book lsf[2]; /* 24 kHz: two-stage LSF books of 30 and 40 bits; parts = 0: envelope.c's */
    Network *net;
} Model;

static Model models[3]; /* 8, 16, 24 kHz */

typedef struct {
    Codec base;
    const Model *model;
    Codec *coder; /* the pulse coder: all of the encoder, and the packets */
    int N, blk;
    DCT4 *dct;
    NetworkState *net;
    double win[2 * MAX_N], acf[ORDER + 1][MAX_N]; /* power spectrum -> autocorrelation */
    PulseSpectrum spec[2];
    /* streams */
    double P0[MAX_N], d_tail[MAX_N], u_tail[MAX_N], d_last, dp_last[ORDER], hist[ORDER], y0;
    uint32_t seed;
    /* this frame */
    double e[MAX_N], a[ORDER], level;
    float in[STEPS * 4 * (MAX_N / STEPS) + MAX_N + 2], out[MAX_N];
} Neural;

/* -------------------------------------------------------------------------------------
 * DSP around the network
 * ------------------------------------------------------------------------------------- */
/* X -> this frame's N samples (windowed inverse MDCT, overlap-add). */
static void overlap_add(const Neural *s, const double *X, double *tail, double *out) {
    double y[2 * MAX_N];
    mdct_transpose(s->dct, X, y);
    for (int n = 0; n < s->N; n++) {
        out[n] = tail[n] + y[n] * s->win[n];
        tail[n] = y[s->N + n] * s->win[s->N + n];
    }
}

/* The filter 1 + a_1 z^-1 + ... fitted to the mean power spectrum of two frames. */
static void fit_filter(const Neural *s, const double *P, double *a) {
    double r[ORDER + 1], prev[ORDER];
    for (int l = 0; l <= ORDER; l++) {
        r[l] = 0;
        for (int k = 0; k < s->N; k++) r[l] += P[k] * s->acf[l][k];
    }
    double r0 = fmax(r[0], 1e-12);
    for (int l = 0; l <= ORDER; l++) r[l] /= r0;
    r[0] += 1e-4;
    double err = r[0];
    for (int i = 0; i < ORDER; i++) { /* Levinson */
        double acc = r[i + 1];
        for (int j = 0; j < i; j++) acc += a[j] * r[i - j];
        double k = -acc / err;
        memcpy(prev, a, sizeof prev);
        for (int j = 0; j < i; j++) a[j] = prev[j] + k * prev[i - 1 - j];
        a[i] = k;
        err *= fmax(1 - k * k, 1e-6);
    }
}

static double rms(const double *x, int n) {
    double e = 0;
    for (int i = 0; i < n; i++) e += x[i] * x[i];
    return sqrt(e / n + 1e-10);
}

/* Standard normal noise: xorshift and Box-Muller. */
static float gaussian(Neural *s) {
    double u[2];
    if (!neural_noise) return 0;
    for (int i = 0; i < 2; i++) {
        s->seed ^= s->seed << 13, s->seed ^= s->seed >> 17, s->seed ^= s->seed << 5;
        u[i] = s->seed / 4294967296.0;
    }
    return (float)(sqrt(-2 * log(u[0])) * cos(2 * M_PI * u[1]));
}

int neural_parse(Codec *c, const uint8_t *in, int size) {
    Neural *s = (Neural *)c;
    int frames = c->frame / s->N;
    if (size > 0 && pulses_spectra(s->coder, in, size, s->spec) == frames) return frames;
    for (int i = 0; i < frames; i++) { /* lost: the last frame again, 6 dB down each time */
        s->spec[i] = s->spec[i ? i - 1 : frames - 1];
        s->spec[i].log_gain -= 0.7;
    }
    return frames;
}

const float *neural_prepare(Codec *c, int i) {
    Neural *s = (Neural *)c;
    const PulseSpectrum *f = &s->spec[i];
    int N = s->N, blk = s->blk;
    double X[MAX_N], P[MAX_N], d[MAX_N], u[MAX_N], dp[ORDER + MAX_N];
    float *cond = s->in + STEPS * 4 * blk;

    for (int k = 0; k < N; k++) {
        double log_amp = log(f->E[k]) + f->log_gain, amp = exp(log_amp), power = amp * amp;
        X[k] = amp * f->V[k];
        P[k] = 0.5 * (s->P0[k] + power);
        s->P0[k] = power;
        cond[k] = (float)((log_amp + 4) / 3);
    }
    cond[N] = (float)((f->log_gain + 5) / 2);
    cond[N + 1] = (float)(c->bps / 8000.0);
    overlap_add(s, X, s->d_tail, d);
    overlap_add(s, f->V, s->u_tail, u);
    fit_filter(s, P, s->a);

    memcpy(dp, s->dp_last, sizeof s->dp_last); /* e = A(z) (1 - PRE z^-1) d */
    for (int n = 0; n < N; n++) {
        dp[ORDER + n] = d[n] - PRE * (n ? d[n - 1] : s->d_last);
        s->e[n] = dp[ORDER + n];
        for (int j = 0; j < ORDER; j++) s->e[n] += s->a[j] * dp[ORDER + n - 1 - j];
    }
    s->d_last = d[N - 1];
    memcpy(s->dp_last, dp + N, sizeof s->dp_last);

    double level_d = rms(d, N);
    s->level = rms(s->e, N);
    for (int t = 0; t < STEPS; t++)
        for (int j = 0; j < blk; j++) {
            float *row = s->in + t * 4 * blk;
            int n = t * blk + j;
            row[j] = (float)(s->e[n] / s->level), row[blk + j] = (float)(u[n] * 4);
            row[2 * blk + j] = (float)(d[n] / level_d), row[3 * blk + j] = gaussian(s);
        }
    return s->in;
}

float *neural_answer(Codec *c) { return ((Neural *)c)->out; }

void neural_network(Codec *c) {
    Neural *s = (Neural *)c;
    network_run(s->model->net, s->net, s->in, s->in + STEPS * 4 * s->blk, s->out);
}

void neural_finish(Codec *c, float *pcm) {
    Neural *s = (Neural *)c;
    double y[ORDER + MAX_N];
    memcpy(y, s->hist, sizeof s->hist);
    for (int n = 0; n < s->N; n++) {
        double v = s->e[n] + s->out[n] * s->level; /* the corrected excitation */
        for (int j = 0; j < ORDER; j++) v -= s->a[j] * y[ORDER + n - 1 - j];
        y[ORDER + n] = v;
        s->y0 = v + PRE * s->y0;
        pcm[n] = (float)s->y0;
    }
    memcpy(s->hist, y + s->N, sizeof s->hist);
}

/* -------------------------------------------------------------------------------------
 * Codec interface
 * ------------------------------------------------------------------------------------- */
static int neural_encode(Codec *c, const float *pcm, uint8_t *out) {
    Neural *s = (Neural *)c;
    return s->coder->encode(s->coder, pcm, out);
}

static void neural_decode(Codec *c, const uint8_t *in, int size, float *pcm) {
    Neural *s = (Neural *)c;
    int frames = neural_parse(c, in, in ? size : 0);
    for (int i = 0; i < frames; i++) {
        neural_prepare(c, i);
        neural_network(c);
        neural_finish(c, pcm + i * s->N);
    }
}

static void neural_destroy(Codec *c) {
    Neural *s = (Neural *)c;
    codec_destroy(s->coder);
    dct4_destroy(s->dct);
    network_stop(s->net);
    free(s);
}

Codec *neural_create(int rate, int bps) {
    if (rate != 16000 && rate != 24000) return NULL; /* the rates of the pulse coder */
    const Model *m = &models[rate / 8000 - 1];
    if (!m->net) return NULL;
    Neural *s = calloc(1, sizeof *s);
    int N = rate / 50;
    const Book *lsf = &m->lsf[bps > 4000];
    PulseOptions opt = {.t_min = rate == 24000 ? 60 : 40, .pair = bps == 2000, .parts = lsf->parts};
    for (int i = 0; i < lsf->parts; i++) opt.sizes[i] = lsf->sizes[i], opt.books[i] = lsf->books[i];
    s->model = m, s->N = N, s->blk = N / STEPS, s->seed = 1;
    s->coder = pulses_create_with(rate, bps, &opt);
    s->dct = dct4_create(N);
    s->net = network_start();
    for (int n = 0; n < 2 * N; n++) s->win[n] = sin(M_PI * (n + 0.5) / (2 * N));
    for (int l = 0; l <= ORDER; l++) {
        double v = 2 * M_PI * 60 * l / rate;
        for (int k = 0; k < N; k++) {
            double w = M_PI * (k + 0.5) / N;
            s->acf[l][k] = (1 - 2 * PRE * cos(w) + PRE * PRE) * cos(w * l) * exp(-0.5 * v * v);
        }
    }
    for (int k = 0; k < N; k++) s->spec[0].E[k] = s->spec[1].E[k] = 1; /* before any packet: silence */
    s->spec[0].log_gain = s->spec[1].log_gain = log(1e-5);

    Codec *c = &s->base;
    *c = *s->coder; /* frame, bytes and delay are the pulse coder's */
    c->kind = CODEC_NEURAL;
    c->encode = neural_encode, c->decode = neural_decode, c->destroy = neural_destroy;
    return c;
}

/* -------------------------------------------------------------------------------------
 * Model files: "NPC2", the rate, then for 24 kHz two LSF books (parts, 4 sizes, floats),
 * then the network's weights
 * ------------------------------------------------------------------------------------- */
int neural_load(const uint8_t *file, int size) {
    const uint8_t *at = file, *end = file + size;
    int32_t head[2];
    if (size < 8 || memcmp(file, "NPC2", 4)) return 0;
    memcpy(head, at, sizeof head), at += sizeof head;
    int rate = head[1];
    if (rate != 16000 && rate != 24000) return 0;
    Model *m = &models[rate / 8000 - 1];
    if (m->net) return rate;
    for (int b = 0; rate == 24000 && b < 2; b++) {
        Book *q = &m->lsf[b];
        int32_t shape[5];
        if (end - at < (int)sizeof shape) return 0;
        memcpy(shape, at, sizeof shape), at += sizeof shape;
        if (shape[0] < 1 || shape[0] > 4) return 0;
        q->parts = shape[0];
        for (int i = 0; i < q->parts; i++) {
            q->sizes[i] = shape[1 + i];
            if (q->sizes[i] < 1 || q->sizes[i] > ORDER) return 0;
            size_t bytes = sizeof(float) * 1024 * q->sizes[i];
            if ((size_t)(end - at) < bytes) return 0;
            q->books[i] = malloc(bytes);
            memcpy(q->books[i], at, bytes), at += bytes;
        }
    }
    m->net = network_load(&at, end, rate / 1000);
    return m->net ? rate : 0;
}
