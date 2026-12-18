/* WAX: wavelet bands with adaptive bits, the waveform codec of the write-up.
 *
 * A C port of codecflow's Wavelet + AdaptiveDelta (all bands in "pcm" mode), as
 * make_coders.wavelet_codec(kbps, levels=4, frame=320) builds it. Every 20 ms:
 *
 *   1. A 4-level db5 wavelet tree splits 320 samples into 5 octave bands of
 *      20, 20, 40, 80 and 160 samples (low band first).
 *   2. Each band sends its RMS sigma on a 5-bit log scale.
 *   3. Bits per band come from the scales by reverse water-filling inside the frame's
 *      budget, so the allocation costs nothing: b_j = round(log2 sigma_j - theta).
 *   4. Each sample: b_j-bit midrise quantizer with the Gaussian-optimal step x sigma.
 *      A band with no bits is filled with noise at sigma.
 *
 * The tree runs on a window of four frames, so the frame in the middle sees exactly the
 * same coefficients as the whole-clip transform; this costs one frame of delay in the
 * encoder and one in the decoder.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "bits.h"
#include "codec.h"

#define LEVELS 4
#define BANDS (LEVELS + 1)
#define FRAME 320
#define WINDOW (4 * FRAME)
#define SCALE_BITS 5
#define MAX_BITS 6
#define TAPS 10

int wax_noise = 1; /* 0: no noise in empty bands (only for the parity check) */

static const double LO[TAPS] = {
    0.0033357252854737712, -0.012580751999081999, -0.006241490212798274,
    0.07757149384004572,   -0.032244869584638375, -0.24229488706638203,
    0.13842814590132074,   0.7243085284377729,    0.6038292697971896,
    0.16010239797419293,
};

/* Optimal uniform step for a unit-variance Gaussian at b bits (as in stages.py). */
static const double GAUSS_STEP[8] = {0, 1.596, 0.996, 0.586, 0.335, 0.188, 0.104, 0.057};
static const int SIZES[BANDS] = {20, 20, 40, 80, 160};

typedef struct {
    Codec base;
    int budget;
    double hi[TAPS], rlo[TAPS], rhi[TAPS];
    double log_scale[1 << SCALE_BITS];
    /* encoder: the last four frames of input */
    double in[WINDOW];
    int in_frames;
    /* decoder: the last four frames of decoded bands (FRAME values each) */
    double bands[4][FRAME];
    uint64_t rng;
} Wax;

/* -------------------------------------------------------------------------------------
 * Wavelet tree on a periodic window
 * ------------------------------------------------------------------------------------- */
/* y_n = sum_j h_j x_{(n - j) mod n} */
static void circ(const double *h, const double *x, int n, double *y) {
    for (int i = 0; i < n; i++) {
        double s = 0;
        for (int j = 0; j < TAPS; j++) s += h[j] * x[((i - j) % n + n) % n];
        y[i] = s;
    }
}

static void split(const Wax *s, const double *x, int n, double *a, double *d) {
    double ya[WINDOW], yd[WINDOW];
    circ(LO, x, n, ya);
    circ(s->hi, x, n, yd);
    for (int m = 0; m < n / 2; m++) { /* roll by -TAPS/2, keep even samples */
        a[m] = ya[(2 * m + TAPS / 2) % n];
        d[m] = yd[(2 * m + TAPS / 2) % n];
    }
}

static void merge(const Wax *s, const double *a, const double *d, int half, double *x) {
    int n = 2 * half;
    double ua[WINDOW] = {0}, ud[WINDOW] = {0}, va[WINDOW], vd[WINDOW];
    for (int m = 0; m < half; m++) ua[2 * m] = a[m], ud[2 * m] = d[m];
    circ(s->rlo, ua, n, va);
    circ(s->rhi, ud, n, vd);
    for (int i = 0; i < n; i++) x[i] = va[(i + TAPS / 2 - 1) % n] + vd[(i + TAPS / 2 - 1) % n];
}

/* Bands of a window, low band first, each as one array of the window's length / 2^l. */
static void analyze(const Wax *s, const double *x, double out[BANDS][WINDOW]) {
    double cur[WINDOW];
    int n = WINDOW;
    memcpy(cur, x, sizeof cur);
    for (int l = 0; l < LEVELS; l++) {
        double a[WINDOW];
        split(s, cur, n, a, out[BANDS - 1 - l]);
        n /= 2;
        memcpy(cur, a, sizeof(double) * n);
    }
    memcpy(out[0], cur, sizeof(double) * n);
}

static void synthesize(const Wax *s, double in[BANDS][WINDOW], double *x) {
    double cur[WINDOW];
    int n = WINDOW >> LEVELS;
    memcpy(cur, in[0], sizeof(double) * n);
    for (int b = 1; b < BANDS; b++) {
        merge(s, cur, in[b], n, x);
        n *= 2;
        memcpy(cur, x, sizeof(double) * n);
    }
}

/* -------------------------------------------------------------------------------------
 * Bits per band: reverse water-filling (_bisect in stages.py)
 * ------------------------------------------------------------------------------------- */
static void alloc(const Wax *s, const double *scale, int *bits) {
    double level[BANDS], lo = INFINITY, hi = -INFINITY;
    for (int j = 0; j < BANDS; j++) {
        level[j] = log2(scale[j] + 1e-12);
        lo = fmin(lo, level[j]), hi = fmax(hi, level[j]);
    }
    lo -= MAX_BITS + 1, hi += 1;
    for (int it = 0; it < 40; it++) {
        double th = (lo + hi) / 2;
        int cost = 0;
        for (int j = 0; j < BANDS; j++) {
            double b = nearbyint(level[j] - th); /* half to even, as torch.round */
            cost += (int)fmin(fmax(b, 0), MAX_BITS) * SIZES[j];
        }
        if (cost > s->budget) lo = th;
        else hi = th;
    }
    for (int j = 0; j < BANDS; j++)
        bits[j] = (int)fmin(fmax(nearbyint(level[j] - hi), 0), MAX_BITS);
}

static int scale_index(const Wax *s, double v) {
    double lv = log(v < 1e-12 ? 1e-12 : v);
    int best = 0;
    for (int i = 1; i < (1 << SCALE_BITS); i++)
        if (fabs(lv - s->log_scale[i]) < fabs(lv - s->log_scale[best])) best = i;
    return best;
}

/* -------------------------------------------------------------------------------------
 * Codec interface
 * ------------------------------------------------------------------------------------- */
/* Encodes the frame before the newest one (it needs the newest as look-ahead). */
static int wax_encode(Codec *c, const float *pcm, uint8_t *out) {
    Wax *s = (Wax *)c;
    memmove(s->in, s->in + FRAME, sizeof(double) * (WINDOW - FRAME));
    for (int n = 0; n < FRAME; n++) s->in[WINDOW - FRAME + n] = pcm[n];

    static double bands[BANDS][WINDOW];
    analyze(s, s->in, bands);
    /* window = frames f-2, f-1, f, f+1: code frame f (the third) */
    BitWriter w = {out, 0};
    double scale[BANDS];
    int idx[BANDS], bits[BANDS];
    for (int j = 0; j < BANDS; j++) {
        const double *x = bands[j] + 2 * SIZES[j];
        double e = 0;
        for (int i = 0; i < SIZES[j]; i++) e += x[i] * x[i];
        idx[j] = scale_index(s, sqrt(e / SIZES[j]) + 1e-9);
        scale[j] = exp(s->log_scale[idx[j]]);
        bits_put(&w, idx[j], SCALE_BITS);
    }
    alloc(s, scale, bits);
    for (int j = 0; j < BANDS; j++) {
        if (!bits[j]) continue;
        int top = 1 << (bits[j] - 1);
        const double *x = bands[j] + 2 * SIZES[j];
        for (int i = 0; i < SIZES[j]; i++) {
            double q = floor(x[i] / scale[j] / GAUSS_STEP[bits[j]]);
            q = fmin(fmax(q, -top), top - 1);
            bits_put(&w, (uint32_t)((int)q + top), bits[j]);
        }
    }
    return bits_bytes(&w);
}

static double gaussian(Wax *s) { /* xorshift64* and Box-Muller */
    double u[2];
    for (int i = 0; i < 2; i++) {
        s->rng ^= s->rng >> 12, s->rng ^= s->rng << 25, s->rng ^= s->rng >> 27;
        u[i] = ((s->rng * 2685821657736338717ULL) >> 11) * (1.0 / 9007199254740992.0);
    }
    return sqrt(-2 * log(u[0] + 1e-300)) * cos(2 * M_PI * u[1]);
}

/* Decodes one frame of bands; outputs the frame before it (synthesis look-ahead). */
static void wax_decode(Codec *c, const uint8_t *in, int size, float *pcm) {
    Wax *s = (Wax *)c;
    memmove(s->bands[0], s->bands[1], sizeof(s->bands[0]) * 3);
    double *frame = s->bands[3];

    if (in && size > 0) {
        BitReader r = {in, 0, size * 8};
        double scale[BANDS];
        int bits[BANDS];
        for (int j = 0; j < BANDS; j++) scale[j] = exp(s->log_scale[bits_get(&r, SCALE_BITS)]);
        alloc(s, scale, bits);
        for (int j = 0, off = 0; j < BANDS; off += SIZES[j++]) {
            int top = bits[j] ? 1 << (bits[j] - 1) : 0;
            for (int i = 0; i < SIZES[j]; i++) {
                if (!bits[j]) {
                    frame[off + i] = wax_noise ? gaussian(s) * scale[j] : 0;
                    continue;
                }
                int q = (int)bits_get(&r, bits[j]) - top;
                frame[off + i] = (q + 0.5) * GAUSS_STEP[bits[j]] * scale[j];
            }
        }
    } else { /* lost: the previous frame, quieter */
        for (int i = 0; i < FRAME; i++) frame[i] = 0.5 * s->bands[2][i];
    }

    static double bands[BANDS][WINDOW];
    double x[WINDOW];
    for (int j = 0, off = 0; j < BANDS; off += SIZES[j++])
        for (int f = 0; f < 4; f++)
            memcpy(bands[j] + f * SIZES[j], s->bands[f] + off, sizeof(double) * SIZES[j]);
    synthesize(s, bands, x);
    for (int n = 0; n < FRAME; n++) pcm[n] = (float)x[2 * FRAME + n];
}

static void wax_destroy(Codec *c) { free(c); }

Codec *wax_create(int rate, int bps) {
    if (rate != 16000) return NULL; /* 4 levels: bands of 0.5, 0.5, 1, 2 and 4 kHz */
    Wax *s = calloc(1, sizeof *s);
    int fps = rate / FRAME;
    s->budget = (int)lround((double)bps / fps) - SCALE_BITS * BANDS;
    for (int j = 0; j < TAPS; j++) {
        s->hi[j] = ((j + 1) % 2 ? -1.0 : 1.0) * LO[TAPS - 1 - j];
        s->rlo[j] = LO[TAPS - 1 - j];
    }
    for (int j = 0; j < TAPS; j++) s->rhi[j] = s->hi[TAPS - 1 - j];
    int n = 1 << SCALE_BITS; /* log-uniform on [1e-4, 2], as torch.linspace */
    double lo = log(1e-4), hi = log(2.0), step = (hi - lo) / (n - 1);
    for (int i = 0; i < n; i++)
        s->log_scale[i] = i < n / 2 ? lo + step * i : hi - step * (n - 1 - i);
    s->rng = 0x9E3779B97F4A7C15ULL;

    Codec *c = &s->base;
    c->kind = CODEC_WAX, c->rate = rate, c->bps = bps;
    c->frame = FRAME, c->delay = 2 * FRAME;
    c->max_bytes = (SCALE_BITS * BANDS + s->budget + 7) / 8;
    c->encode = wax_encode, c->decode = wax_decode, c->destroy = wax_destroy;
    return c;
}
