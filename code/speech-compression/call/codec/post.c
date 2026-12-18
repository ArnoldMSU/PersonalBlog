/* Streaming post-filter and mastering: see post.h.
 *
 * Every spectral step runs on its own short-time Fourier transform with the frame size,
 * hop and window of codecflow/post.py, frame by frame as the decoded speech arrives:
 *
 *   post-filter  40 ms frames, hop 20 ms: formant postfilter A(z/0.55)/A(z/0.70), pitch
 *                postfilter, the learned correction, energy kept per frame; then the
 *                fixed dispersion FIR.
 *   master v4    edge-preserving smoothing (32 ms, +-2 frames), deeper valleys between
 *                harmonics above 2 kHz (32 ms), hiss in vowels shaped into harmonics
 *                (64 ms) together with the low cut and the light low-pass; then the
 *                compressor, the level and a look-ahead limiter, sample by sample.
 *
 * Offline, the level is the RMS of the whole clip; here it is a running RMS of the
 * speech so far (frames above -55 dBFS, time constant 3 s).
 */
#include "post.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "lpc.h"
#include "tables.h"

#define MAX_FFT 2048 /* the 64 ms STFT at 24 kHz */
#define MAX_BINS (MAX_FFT / 2 + 1)

/* -------------------------------------------------------------------------------------
 * FFT (radix 2, complex, in place)
 * ------------------------------------------------------------------------------------- */
#define TW_N 4096 /* the largest FFT: the pitch autocorrelation of a 2048-sample frame */
static double tw_cos[TW_N / 2], tw_sin[TW_N / 2];

static void fft(double *re, double *im, int n, int inverse) {
    if (tw_cos[0] == 0) /* twiddles e^{-2 pi i k / TW_N}, once */
        for (int k = 0; k < TW_N / 2; k++)
            tw_cos[k] = cos(2 * M_PI * k / TW_N), tw_sin[k] = sin(2 * M_PI * k / TW_N);
    for (int i = 1, j = 0; i < n; i++) { /* bit reversal */
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        int step = TW_N / len;
        for (int i = 0; i < n; i += len)
            for (int k = 0; k < len / 2; k++) {
                double wr = tw_cos[k * step], wi = inverse ? tw_sin[k * step] : -tw_sin[k * step];
                double *ar = re + i + k, *ai = im + i + k;
                double *br = re + i + k + len / 2, *bi = im + i + k + len / 2;
                double tr = *br * wr - *bi * wi, ti = *br * wi + *bi * wr;
                *br = *ar - tr, *bi = *ai - ti;
                *ar += tr, *ai += ti;
            }
    }
    if (inverse)
        for (int i = 0; i < n; i++) re[i] /= n, im[i] /= n;
}

/* -------------------------------------------------------------------------------------
 * Streaming STFT: analysis, a per-frame spectral change, overlap-add
 * ------------------------------------------------------------------------------------- */
typedef struct Stft Stft;

struct Stft {
    int fft, win, hop, la, R; /* frame i is changed once frame i + la is in */
    double *window, *norm;    /* symmetric Hann; sum of squared windows per position */
    double *in, *ola;         /* the last `win` input samples; overlap-add */
    double *frames;           /* R windowed frames (win) */
    double *re, *im;          /* R spectra (fft / 2 + 1 bins) */
    long j;                   /* next frame */
    void *user;
    void (*analyze)(Stft *s, int slot); /* optional, when frame `slot` comes in */
    void (*change)(Stft *s, int slot, double *gain_re, double *gain_im);
    /* FIFO from any block size to hops */
    double *fifo_in, *fifo_out;
    int n_in, n_out;
};

static double *zeros(size_t n) { return calloc(n, sizeof(double)); }

static int gcd(int a, int b) { return b ? gcd(b, a % b) : a; }

/* `block`: size of the blocks stft_run() gets; the output FIFO starts with as many
 * zeros as the hops can fall behind them: hop - gcd(block, hop). */
static void stft_init(Stft *s, int fft_size, int win, int hop, int la, int block) {
    s->fft = fft_size, s->win = win, s->hop = hop, s->la = la, s->R = 2 * la + 1;
    s->window = zeros(win), s->norm = zeros(hop);
    for (int n = 0; n < win; n++) s->window[n] = 0.5 - 0.5 * cos(2 * M_PI * n / (win - 1));
    for (int p = 0; p < hop; p++)
        for (int t = 0; p + t * hop < win; t++) s->norm[p] += s->window[p + t * hop] * s->window[p + t * hop];
    s->in = zeros(win), s->ola = zeros(win);
    s->frames = zeros((size_t)s->R * win);
    s->re = zeros((size_t)s->R * (fft_size / 2 + 1)), s->im = zeros((size_t)s->R * (fft_size / 2 + 1));
    s->fifo_in = zeros(hop), s->fifo_out = zeros(2 * hop + 8192);
    s->n_out = hop - gcd(block, hop);
}

static void stft_free(Stft *s) {
    double *bufs[] = {s->window, s->norm, s->in, s->ola, s->frames, s->re, s->im, s->fifo_in, s->fifo_out};
    for (size_t i = 0; i < sizeof bufs / sizeof *bufs; i++) free(bufs[i]);
}

/* Samples of delay: algorithmic (win + (la - 1) hop) plus the FIFO's zeros. */
static int stft_delay(const Stft *s, int block) {
    return s->win + (s->la - 1) * s->hop + s->hop - gcd(block, s->hop);
}

static int bins(const Stft *s) { return s->fft / 2 + 1; }

static int slot(const Stft *s, long frame) { return (int)(((frame % s->R) + s->R) % s->R); }

/* One hop in, one hop out. */
static void stft_hop(Stft *s, const double *x, double *y) {
    int win = s->win, hop = s->hop, nb = bins(s), off = (s->fft - win) / 2;
    double re[MAX_FFT], im[MAX_FFT];

    memmove(s->in, s->in + hop, sizeof(double) * (win - hop));
    memcpy(s->in + win - hop, x, sizeof(double) * hop);

    /* analysis of frame j: the last `win` samples, windowed, centred in the FFT */
    int sj = slot(s, s->j);
    double *frame = s->frames + (size_t)sj * win;
    for (int n = 0; n < win; n++) frame[n] = s->in[n] * s->window[n];
    memset(re, 0, sizeof re), memset(im, 0, sizeof im);
    memcpy(re + off, frame, sizeof(double) * win);
    fft(re, im, s->fft, 0);
    memcpy(s->re + (size_t)sj * nb, re, sizeof(double) * nb);
    memcpy(s->im + (size_t)sj * nb, im, sizeof(double) * nb);
    if (s->analyze) s->analyze(s, sj);

    /* change frame i = j - la, back to time, overlap-add */
    int si = slot(s, s->j - s->la);
    double gre[MAX_BINS], gim[MAX_BINS];
    for (int b = 0; b < nb; b++) gre[b] = 1, gim[b] = 0;
    s->change(s, si, gre, gim);
    const double *sr = s->re + (size_t)si * nb, *sim = s->im + (size_t)si * nb;
    for (int b = 0; b < nb; b++) {
        re[b] = sr[b] * gre[b] - sim[b] * gim[b];
        im[b] = sr[b] * gim[b] + sim[b] * gre[b];
    }
    for (int b = 1; b < s->fft / 2; b++) re[s->fft - b] = re[b], im[s->fft - b] = -im[b];
    im[0] = 0, im[s->fft / 2] = 0;
    fft(re, im, s->fft, 1);
    for (int n = 0; n < win; n++) s->ola[n] += re[off + n] * s->window[n];
    for (int n = 0; n < hop; n++) y[n] = s->ola[n] / (s->norm[n] > 1e-11 ? s->norm[n] : 1e-11);
    memmove(s->ola, s->ola + hop, sizeof(double) * (win - hop));
    memset(s->ola + win - hop, 0, sizeof(double) * hop);
    s->j++;
}

/* A block in place, through the FIFOs: all of it in, then as many samples out. Blocks
 * of the size given to stft_init() never find the output FIFO short. */
static void stft_run(Stft *s, double *x, int n) {
    for (int i = 0; i < n; i++) {
        s->fifo_in[s->n_in++] = x[i];
        if (s->n_in == s->hop) {
            stft_hop(s, s->fifo_in, s->fifo_out + s->n_out);
            s->n_out += s->hop;
            s->n_in = 0;
        }
    }
    int have = s->n_out < n ? s->n_out : n;
    memcpy(x, s->fifo_out, sizeof(double) * have);
    memset(x + have, 0, sizeof(double) * (n - have));
    s->n_out -= have;
    memmove(s->fifo_out, s->fifo_out + have, sizeof(double) * s->n_out);
}

/* -------------------------------------------------------------------------------------
 * Pitch of a windowed frame (post.py _pitch): centre-clipped autocorrelation
 * ------------------------------------------------------------------------------------- */
static void pitch(const double *frame, int n, int rate, int fractional, double *lag_out, double *v_out) {
    static double x[TW_N], xi[TW_N];
    double mean = 0, top = 0;
    for (int i = 0; i < n; i++) mean += frame[i];
    mean /= n;
    for (int i = 0; i < n; i++) x[i] = frame[i] - mean, top = fmax(top, fabs(x[i]));
    double c = 0.3 * top;
    for (int i = 0; i < n; i++) x[i] = fabs(x[i]) > c ? x[i] - (x[i] > 0 ? c : -c) : 0;

    /* autocorrelation through the FFT, zero-padded to 2^ceil(log2(2n - 1)), as post.py */
    int nf = 1;
    while (nf < 2 * n - 1) nf <<= 1;
    for (int i = n; i < nf; i++) x[i] = 0;
    for (int i = 0; i < nf; i++) xi[i] = 0;
    fft(x, xi, nf, 0);
    for (int i = 0; i < nf; i++) x[i] = x[i] * x[i] + xi[i] * xi[i], xi[i] = 0;
    fft(x, xi, nf, 1);
    const double *r = x, r0 = x[0];

    int lo = (int)(rate / 400.0), hi = (int)(rate / 60.0);
    int lag = lo;
    for (int l = lo + 1; l <= hi; l++)
        if (r[l] > r[lag]) lag = l;
    double v = r0 > 0 ? r[lag] / fmax(r0, 1e-12) : 0;
    double shift = 0;
    if (fractional) {
        double a = r[lag - 1], b = r[lag], cc = r[lag + 1], den = a - 2 * b + cc;
        if (fabs(den) > 1e-12) shift = fmin(fmax(0.5 * (a - cc) / den, -0.5), 0.5);
    }
    *lag_out = lag + shift, *v_out = v;
}

static double sigmoid(double x) { return 1 / (1 + exp(-x)); }

/* -------------------------------------------------------------------------------------
 * The post-filter (post.py postprocess with the learned correction, tilt off)
 * ------------------------------------------------------------------------------------- */
typedef struct {
    Stft stft;
    int rate, order;
    const float *mix, *eq, *disp;
    double disp_norm, fir_past[32];
} Filter;

/* A(z / gamma) at the FFT's bins: (re, im). */
static void response(const double *a, int order, double gamma, int fft_size, int nb, double *re, double *im) {
    for (int b = 0; b < nb; b++) {
        double sr = 1, si = 0, g = 1;
        for (int m = 1; m <= order; m++) {
            g *= gamma;
            double ang = -2 * M_PI * b * m / fft_size;
            sr += -a[m - 1] * g * cos(ang), si += -a[m - 1] * g * sin(ang);
        }
        re[b] = sr, im[b] = si;
    }
}

static void filter_change(Stft *s, int si, double *gre, double *gim) {
    Filter *f = s->user;
    int nb = bins(s), win = s->win;
    const double *frame = s->frames + (size_t)si * win;

    double r[LPC_MAX_ORDER + 1], a[LPC_MAX_ORDER];
    lpc_autocorr(frame, win, f->order, r);
    r[0] = r[0] * (1 + 1e-9) + win * 1e-12; /* + the tiny white noise post.py adds */
    lpc_levinson(r, f->order, a, NULL);

    double nr[MAX_BINS], ni[MAX_BINS], dr[MAX_BINS], di[MAX_BINS];
    response(a, f->order, 0.55, s->fft, nb, nr, ni);
    response(a, f->order, 0.70, s->fft, nb, dr, di);
    double lag, v;
    pitch(frame, win, f->rate, 0, &lag, &v);
    double g = 0.5 * v * (v > 0.5);

    /* learned correction from the envelope log |1/A| at 32 bins */
    double er[MAX_BINS], ei[MAX_BINS], feat[32], mean = 0, band[32] = {0};
    if (f->mix) response(a, f->order, 1.0, s->fft, nb, er, ei);
    for (int i = 0; i < 32 && f->mix; i++) {
        int b = (int)nearbyint(i * (nb - 1) / 31.0);
        feat[i] = -log(sqrt(er[b] * er[b] + ei[b] * ei[b]) + 1e-9);
        mean += feat[i] / 32;
    }
    for (int c = 0; c < 32 && f->mix; c++) {
        band[c] = f->eq[c];
        for (int i = 0; i < 32; i++) band[c] += (feat[i] - mean) * f->mix[i * 32 + c];
    }

    double e0 = 0, e1 = 0;
    const double *sr = s->re + (size_t)si * nb, *sim = s->im + (size_t)si * nb;
    for (int b = 0; b < nb; b++) {
        double den = dr[b] * dr[b] + di[b] * di[b];
        double hr = (nr[b] * dr[b] + ni[b] * di[b]) / den, hi = (ni[b] * dr[b] - nr[b] * di[b]) / den;
        double ang = -2 * M_PI * (double)b / s->fft * lag; /* pitch postfilter */
        double pr = (1 + g * cos(ang)) / (1 + g), pi = g * sin(ang) / (1 + g);
        double tr = hr * pr - hi * pi, ti = hr * pi + hi * pr;
        double pos = b * 31.0 / (nb - 1); /* linear, align_corners */
        int i0 = (int)pos < 31 ? (int)pos : 30;
        double t = pos - i0, curve = exp(band[i0] * (1 - t) + band[i0 + 1] * t);
        gre[b] = tr * curve, gim[b] = ti * curve;
        double s2 = sr[b] * sr[b] + sim[b] * sim[b];
        e0 += s2, e1 += s2 * (gre[b] * gre[b] + gim[b] * gim[b]);
    }
    double keep = sqrt(e0 / (e1 + 1e-12)); /* automatic gain control */
    for (int b = 0; b < nb; b++) gre[b] *= keep, gim[b] *= keep;
}

static void filter_run(Filter *f, double *x, int n) {
    stft_run(&f->stft, x, n);
    for (int i = 0; i < n; i++) { /* dispersion: y_n = sum_k h_k x_{n-k} */
        memmove(f->fir_past + 1, f->fir_past, sizeof(double) * 31);
        f->fir_past[0] = x[i];
        double acc = 0;
        for (int k = 0; k < 32; k++) acc += f->disp[k] * f->fir_past[k];
        x[i] = acc * f->disp_norm;
    }
}

/* -------------------------------------------------------------------------------------
 * Mastering, spectral part
 * ------------------------------------------------------------------------------------- */
/* Edge-preserving smoothing: each |S| cell averaged with its neighbours (+-2 frames,
 * +-1 bin) weighted by how close their levels are (Gaussian, 4 dB). */
typedef struct {
    Stft stft;
    double *level; /* R x bins: 20 log10 |S| */
} Smooth;

static void smooth_analyze(Stft *s, int sj) {
    Smooth *m = s->user;
    int nb = bins(s);
    for (int b = 0; b < nb; b++) {
        double re = s->re[(size_t)sj * nb + b], im = s->im[(size_t)sj * nb + b];
        m->level[(size_t)sj * nb + b] = 20 * log10(sqrt(re * re + im * im) + 1e-9);
    }
}

static void smooth_change(Stft *s, int si, double *gre, double *gim) {
    Smooth *m = s->user;
    int nb = bins(s), la = s->la;
    long i = s->j - la;
    const double *L = m->level + (size_t)si * nb;
    (void)gim;
    for (int b = 0; b < nb; b++) {
        double num = 0, den = 0;
        for (int df = -1; df <= 1; df++) {
            int bb = b + df < 0 ? 0 : (b + df >= nb ? nb - 1 : b + df);
            for (int dt = -la; dt <= la; dt++) {
                double near = m->level[(size_t)slot(s, i + dt) * nb + bb];
                double z = (near - L[b]) / 4.0, tz = (double)dt / la;
                double w = exp(-0.5 * z * z) * exp(-0.5 * tz * tz);
                num += w * near, den += w;
            }
        }
        gre[b] = pow(10, (num / den - L[b]) / 20);
    }
}

/* Deeper valleys between harmonics above 2 kHz in voiced frames. */
typedef struct {
    Stft stft;
    int rate;
} Dehiss;

static void dehiss_change(Stft *s, int si, double *gre, double *gim) {
    Dehiss *d = s->user;
    int nb = bins(s);
    double lag, v, mag[MAX_BINS];
    (void)gim;
    pitch(s->frames + (size_t)si * s->win, s->win, d->rate, 0, &lag, &v);
    v = fmax(v - 0.3, 0) / 0.7;
    for (int b = 0; b < nb; b++) {
        double re = s->re[(size_t)si * nb + b], im = s->im[(size_t)si * nb + b];
        mag[b] = sqrt(re * re + im * im);
    }
    for (int b = 0; b < nb; b++) {
        double sum = 0;
        int count = 0;
        for (int k = b - 3; k <= b + 3; k++)
            if (k >= 0 && k < nb) sum += mag[k], count++;
        double ratio = fmin(mag[b] / (sum / count + 1e-12), 1.0);
        double f = (double)b * d->rate / s->fft, above = sigmoid((f - 2000.0) / 200.0);
        gre[b] = fmax(pow(ratio, v * above), pow(10, -12 / 20.0));
    }
}

/* Noise above 2.5 kHz in vowels shaped into the frame's harmonics, plus the master's
 * low cut (2nd order at 70 Hz) and light low-pass (0.9 x Nyquist), zero phase. */
typedef struct {
    Stft stft;
    int rate;
} Harmonize;

static void harmonize_change(Stft *s, int si, double *gre, double *gim) {
    Harmonize *h = s->user;
    int nb = bins(s);
    double lag, v;
    (void)gim;
    pitch(s->frames + (size_t)si * s->win, s->win, h->rate, 1, &lag, &v);
    v = fmin(fmax((v - 0.4) / 0.4, 0), 1);
    double floor_gain = pow(10, -15 / 20.0), nyq = h->rate / 2.0;
    for (int b = 0; b < nb; b++) {
        double f = (double)b * h->rate / s->fft;
        double comb = pow((1 + cos(2 * M_PI * f * lag / h->rate)) / 2, 2.0);
        comb = fmax(comb, floor_gain);
        double g = 1 - sigmoid((f - 2500.0) / 200.0) * v * (1 - comb);
        double cut = 1 / sqrt(1 + pow(70.0 / (f + 1e-9), 4));
        double lp = 1 / sqrt(1 + pow(f / (0.9 * nyq), 4));
        gre[b] = g * cut * lp;
    }
}

/* -------------------------------------------------------------------------------------
 * Mastering, time part: compressor, level, limiter
 * ------------------------------------------------------------------------------------- */
typedef struct {
    int rate, k;                 /* RMS window (10 ms) and its half */
    double *x;                   /* delay line of the input (2 k) */
    double sum2;                 /* running sum of x^2 over the window */
    double ref2, out2;           /* running mean squares (speech only), in and out */
    double gain_db, att, rel;    /* compressor */
    double *y, *need;            /* limiter: delayed output and needed gains (k + 1) */
    double ramp_sum, lim_gain, lim_rel;
    double *ramp;                /* last k + 1 look-ahead minima */
    int pos;
    long n;
} Dynamics;

static void dynamics_init(Dynamics *d, int rate) {
    d->rate = rate, d->k = rate / 200; /* half of 10 ms */
    d->x = zeros(2 * d->k);
    d->ref2 = d->out2 = 0.05 * 0.05;
    d->att = exp(-1 / (0.005 * rate)), d->rel = exp(-1 / (0.060 * rate));
    d->y = zeros(d->k + 1), d->need = zeros(d->k + 1), d->ramp = zeros(d->k + 1);
    for (int i = 0; i <= d->k; i++) d->need[i] = 1, d->ramp[i] = 1;
    d->ramp_sum = d->k + 1, d->lim_gain = 1, d->lim_rel = exp(-1 / (0.080 * rate));
}

static void dynamics_free(Dynamics *d) { free(d->x), free(d->y), free(d->need), free(d->ramp); }

static double dynamics_sample(Dynamics *d, double in) {
    int K = 2 * d->k, L = d->k + 1;
    /* centred 10 ms RMS: the sample in the middle of the delay line */
    double out_x = d->x[d->pos % K];
    d->sum2 += in * in - out_x * out_x;
    d->x[d->pos % K] = in;
    double mid = d->x[(d->pos + d->k + 1) % K];
    double ms = fmax(d->sum2, 0) / K;

    /* running speech level (time constant 3 s, frames above -55 dBFS) */
    double a = exp(-1 / (3.0 * d->rate));
    if (ms > pow(10, -55 / 10.0)) d->ref2 = a * d->ref2 + (1 - a) * ms;

    /* compressor, 2:1 above -26 dB with the level set to -20 dB */
    double level = 20 * log10(sqrt(ms) / (sqrt(d->ref2) + 1e-12) + 1e-9);
    double over = fmax(level + 6.0, 0), target = -over * 0.5;
    double c = target > d->gain_db ? d->rel : d->att;
    d->gain_db = c * d->gain_db + (1 - c) * target;
    double y = mid * pow(10, d->gain_db / 20);

    /* level: -20 dB RMS of speech */
    if (ms > pow(10, -55 / 10.0)) d->out2 = a * d->out2 + (1 - a) * y * y;
    double make_up = fmin(0.1 / (sqrt(d->out2) + 1e-12), 30.0);
    y *= make_up;

    /* limiter at -1 dB: gain that keeps every peak under the ceiling, as the minimum
     * over the next 5 ms, ramped in over 5 ms, released over 80 ms */
    double ceil_v = pow(10, -1 / 20.0);
    int p = (int)(d->n % L);
    d->y[p] = y;
    double y_out = d->y[(p + 1) % L]; /* written k samples ago */
    d->need[p] = fmin(ceil_v / (fabs(y) + 1e-12), 1.0);
    double ahead = 1;
    for (int i = 0; i < L; i++) ahead = fmin(ahead, d->need[i]);
    d->ramp_sum += ahead - d->ramp[p];
    d->ramp[p] = ahead;
    double ramp = d->ramp_sum / L;
    d->lim_gain = ramp > d->lim_gain ? d->lim_rel * d->lim_gain + (1 - d->lim_rel) * ramp : ramp;
    double out = y_out * d->lim_gain;
    d->pos++, d->n++;
    return fmin(fmax(out, -ceil_v), ceil_v);
}

/* -------------------------------------------------------------------------------------
 * The chain
 * ------------------------------------------------------------------------------------- */
typedef struct {
    Filter filter;
    Smooth smooth;
    Dehiss dehiss;
    Harmonize harmonize;
    Dynamics dyn;
    double *buf;
    int buf_size;
} Chain;

static int pow2_round(double v) { return 1 << (int)nearbyint(log2(v)); }

Post *post_create(int rate, int flags, int block) {
    Post *p = calloc(1, sizeof *p);
    Chain *c = calloc(1, sizeof *c);
    p->rate = rate, p->flags = flags, p->impl = c;
    int wb = rate == 16000, fb = rate == 24000;

    Filter *f = &c->filter;
    int hop = rate / 50, win = 2 * hop;
    stft_init(&f->stft, 1 << (int)ceil(log2(win)), win, hop, 0, block);
    f->stft.user = f, f->stft.change = filter_change;
    f->rate = rate, f->order = wb || fb ? 16 : 10;
    f->mix = wb ? POST_WB_MIX : POST_NB_MIX, f->eq = wb ? POST_WB_EQ : POST_NB_EQ;
    if (wb && (flags & POST_BINS)) f->mix = POST_WB_BINS_MIX, f->eq = POST_WB_BINS_EQ;
    if ((flags & POST_PLAIN) || fb) f->mix = NULL, f->eq = NULL; /* the AMR chain alone */
    f->disp = fb ? POST_FB_DISPERSION : wb ? POST_WB_DISPERSION : POST_NB_DISPERSION;
    double e = 0;
    for (int k = 0; k < 32; k++) e += (double)f->disp[k] * f->disp[k];
    f->disp_norm = 1 / sqrt(e);

    int n_small = pow2_round(0.032 * rate), n_big = pow2_round(0.064 * rate);
    Smooth *m = &c->smooth;
    stft_init(&m->stft, n_small, n_small, n_small / 4, 2, block);
    m->stft.user = m, m->stft.analyze = smooth_analyze, m->stft.change = smooth_change;
    m->level = zeros((size_t)m->stft.R * (n_small / 2 + 1));
    Dehiss *d = &c->dehiss;
    stft_init(&d->stft, n_small, n_small, n_small / 4, 0, block);
    d->stft.user = d, d->stft.change = dehiss_change, d->rate = rate;
    Harmonize *h = &c->harmonize;
    stft_init(&h->stft, n_big, n_big, n_big / 4, 0, block);
    h->stft.user = h, h->stft.change = harmonize_change, h->rate = rate;
    dynamics_init(&c->dyn, rate);

    if (flags & POST_FILTER) p->delay += stft_delay(&f->stft, block);
    if (flags & POST_MASTER)
        p->delay += stft_delay(&m->stft, block) + stft_delay(&d->stft, block) +
                    stft_delay(&h->stft, block) + 2 * c->dyn.k - 1;
    return p;
}

void post_process(Post *p, float *x, int n) {
    Chain *c = p->impl;
    if (n > c->buf_size) c->buf = realloc(c->buf, sizeof(double) * n), c->buf_size = n;
    double *b = c->buf;
    for (int i = 0; i < n; i++) b[i] = x[i];
    if (p->flags & POST_FILTER) filter_run(&c->filter, b, n);
    if (p->flags & POST_MASTER) {
        stft_run(&c->smooth.stft, b, n);
        stft_run(&c->dehiss.stft, b, n);
        stft_run(&c->harmonize.stft, b, n);
        for (int i = 0; i < n; i++) b[i] = dynamics_sample(&c->dyn, b[i]);
    }
    for (int i = 0; i < n; i++) x[i] = (float)b[i];
}

void post_destroy(Post *p) {
    if (!p) return;
    Chain *c = p->impl;
    stft_free(&c->filter.stft), stft_free(&c->smooth.stft), stft_free(&c->dehiss.stft);
    stft_free(&c->harmonize.stft);
    free(c->smooth.level);
    dynamics_free(&c->dyn);
    free(c->buf);
    free(c);
    free(p);
}
