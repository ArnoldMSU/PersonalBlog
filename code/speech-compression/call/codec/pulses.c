/* MDCT-domain LPC with sparse pulses: the codec of the write-up at 8-16 kbps, 16 kHz
 * (version 2 also at 24 kHz: N = 480, order-16 LPC, LSFs 4 x 10 bits).
 *
 * A C port of codecflow's PulseLPC (stages.py), frame by frame instead of the whole clip
 * at once, with the same numbers. Each 20 ms frame of N = 320 samples:
 *
 *   1. MDCT of the 2N samples around it (sine window, 50 % overlap): X_k, k < N.
 *   2. LPC fitted on the same windowed samples, sent as 10 LSFs with a split VQ
 *      (30 bits). Its envelope E_k = 1 / |A(e^{jw_k})| at the bin frequencies.
 *   3. U = X / E is flat. It is sent as a pulse signal p on the 2N samples, with
 *      X ~ g E (B p), B = the windowed MDCT: one pitch train (period T, phase, one
 *      amplitude) and K single pulses, chosen greedily by matching pursuit with every
 *      amplitude refitted by least squares, under the perceptual weight E^-1/2.
 *   4. Amplitudes get 3 bits each, relative to the largest; the frame gain g (6 bits,
 *      log scale) absorbs the scale. Positions are one combinatorial number.
 *
 * The decoder rebuilds X = g E (B p), inverse MDCT, overlap-add. Frame layout:
 *   LSF 10+10+10 | gain 6 | train T, phase, amp | positions | K amplitudes x 3 bits.
 *
 * Version 2 (CODEC_PULSES_V2, the default of the call) changes three things, each of
 * which raised PESQ on held-out speakers:
 *   - companding: the search runs on sgn U |U/s|^0.7 s (s the frame RMS of U), which
 *     brings the harmonic peaks and the bins between them closer in size; the decoder
 *     expands the pulse spectrum back, |V/s|^(1/0.7) s with s the RMS of V;
 *   - folded positions: pulses on the N positions of the folded frame (B = DCT-IV)
 *     instead of its 2N samples: fewer position bits, more pulses;
 *   - the search weight also follows the critical-band density, (dz/df)^0.5.
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "bits.h"
#include "codec.h"
#include "envelope.h"
#include "fft.h"
#include "lpc.h"
#include "pulses.h"
#include "tables.h"

#define ORDER ENV_MAX_ORDER
#define GAIN_BITS 6
#define AMP_BITS 3
#define TOP_TRAINS 16
#define MAX_PULSES 80
#define ALPHA 0.7 /* v2 companding exponent */
#define BARK 0.5  /* v2 weight exponent on the Bark density */

typedef struct {
    Codec base;
    int N, P, K;                   /* hop, pulse positions (2N, or N folded), pulses */
    int v2;                        /* companding, folded positions, Bark weight */
    double shift;                  /* atom j's frequency: pi (j + 1/2 + shift) / N */
    double *pwin;                  /* window on the pulse positions (ones when folded) */
    double *density;               /* v2: (dz/df)^BARK per bin, mean of dz/df = 1 */
    int t_min, t_bits, phase_bits; /* pitch train: periods t_min .. t_min + 2^t_bits - 1 */
    double *win;                   /* sine window (2N); B = MDCT of the windowed samples */
    DCT4 *dct;                     /* the MDCT runs as a fold and a DCT-IV */
    FFT *fft_n;                    /* N points, for the norms of B's columns */
    double gain[1 << GAIN_BITS], log_gain[1 << GAIN_BITS];
    Envelope env;
    int pair;                      /* two frames per packet share one envelope (2 kbps) */
    int enc_started, dec_started;  /* pairs: whether enc_lsf / dec_lsf hold a pair yet */
    double enc_lsf[ORDER], dec_lsf[ORDER]; /* pairs: the previous pair's decoded LSFs */
    Binomials binom;
    /* streams */
    double *prev_in, *overlap, *last_X;
    /* scratch */
    double *raw, *X, *E, *w, *Lw, *Xw, *corr, *norm, *atoms, *r, *p, *y;
    double *t_score;
    int *t_index;
} Pulses;

/* -------------------------------------------------------------------------------------
 * Small helpers
 * ------------------------------------------------------------------------------------- */
/* Critical-band rate z(f) in Bark (Zwicker and Terhardt 1980). */
static double bark(double f) { return 13 * atan(0.00076 * f) + 3.5 * atan((f / 7500) * (f / 7500)); }

/* b-bit midrise level of u: (i + 1/2) step, i clamped to [-2^(b-1), 2^(b-1) - 1]. */
static int midrise_index(double u, int bits, double step) {
    int top = 1 << (bits - 1);
    double i = floor(u / step);
    if (i < -top) i = -top;
    if (i > top - 1) i = top - 1;
    return (int)i + top;
}

static double amp_step(void) { return 1.0 / ((1 << (AMP_BITS - 1)) - 0.5); }

static double amp_level(int index) {
    double v = (index - (1 << (AMP_BITS - 1)) + 0.5) * amp_step();
    return v > 1 ? 1 : (v < -1 ? -1 : v);
}

/* Nearest level of the log-uniform gain quantizer (first one on ties). */
static int gain_index(const Pulses *s, double v) {
    double lv = log(v < 1e-12 ? 1e-12 : v);
    int best = 0;
    for (int i = 1; i < (1 << GAIN_BITS); i++)
        if (fabs(lv - s->log_gain[i]) < fabs(lv - s->log_gain[best])) best = i;
    return best;
}

/* B^T v (P values) from v (N): the transposed MDCT, then the window; or, folded, the
 * DCT-IV (its own transpose). */
static void basis_t(const Pulses *s, const double *v, double *out) {
    if (s->v2) return dct4_run(s->dct, v, out);
    mdct_transpose(s->dct, v, out);
    for (int n = 0; n < s->P; n++) out[n] *= s->win[n];
}

/* B u (N values) from u (P): the MDCT of the windowed samples, or the DCT-IV. */
static void basis(const Pulses *s, const double *u, double *out) {
    if (s->v2) return dct4_run(s->dct, u, out);
    double x[1280];
    for (int n = 0; n < s->P; n++) x[n] = u[n] * s->win[n];
    mdct_forward(s->dct, x, out);
}

/* v2: the power law on a flat spectrum, |v/s|^e s with s its RMS (sign kept). */
static void power_law(double *v, int n, double e) {
    double s = 0;
    for (int i = 0; i < n; i++) s += v[i] * v[i];
    s = sqrt(s / n) + 1e-9;
    for (int i = 0; i < n; i++) v[i] = v[i] == 0 ? 0 : copysign(pow(fabs(v[i]) / s, e) * s, v[i]);
}

/* norm_j = sum_k a_k B_kj^2 for all P columns j. With C_kj^2 = (1 + cos 2 theta_kj) / N
 * the cosine sum is one N-point FFT: sum_k a_k cos(2 pi (k + 1/2) s_j / N),
 * s_j = j + 1/2 + shift (shift N/2 for the MDCT, 0 folded). */
static void column_norms(const Pulses *s, const double *a, double *norm) {
    int N = s->N;
    Complex b[1024], F[1024]; /* N <= 480 */
    double total = 0;
    for (int k = 0; k < N; k++) {
        double ang = 2 * M_PI * k * (0.5 + s->shift) / N;
        b[k] = (Complex){a[k] * cos(ang), a[k] * sin(ang)};
        total += a[k];
    }
    fft_run(s->fft_n, b, F, +1);
    for (int j = 0; j < s->P; j++) {
        double sj = j + 0.5 + s->shift, ang = M_PI * sj / N;
        Complex f = F[j % N];
        double c = f.re * cos(ang) - f.im * sin(ang);
        norm[j] = s->pwin[j] * s->pwin[j] * (total + c) / N;
    }
}

static double dot(const double *a, const double *b, int n) {
    double s = 0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

/* Least squares amplitudes of the atoms chosen so far, for target x: the normal
 * equations G amp = b with G = L L^T (Cholesky). A new atom adds one row to G, b and L,
 * so each step costs one row instead of the whole factorisation. */
typedef struct {
    int m;
    double L[(MAX_PULSES + 1) * (MAX_PULSES + 1)], b[MAX_PULSES + 1];
} LeastSquares;

static void least_squares_add(LeastSquares *ls, const double *atoms, int N, const double *x, double *amp) {
    int i = ls->m++, m = MAX_PULSES + 1;
    const double *a = atoms + (size_t)i * N;
    double *row = ls->L + i * m;
    ls->b[i] = dot(a, x, N);
    for (int j = 0; j <= i; j++) row[j] = dot(a, atoms + (size_t)j * N, N);
    for (int j = 0; j <= i; j++) { /* row i of L */
        double v = row[j];
        for (int t = 0; t < j; t++) v -= row[t] * ls->L[j * m + t];
        row[j] = (i == j) ? sqrt(v > 1e-300 ? v : 1e-300) : v / ls->L[j * m + j];
    }
    for (int r = 0; r < ls->m; r++) { /* L z = b */
        double v = ls->b[r];
        for (int t = 0; t < r; t++) v -= ls->L[r * m + t] * amp[t];
        amp[r] = v / ls->L[r * m + r];
    }
    for (int r = ls->m - 1; r >= 0; r--) { /* L^T amp = z */
        double v = amp[r];
        for (int t = r + 1; t < ls->m; t++) v -= ls->L[t * m + r] * amp[t];
        amp[r] = v / ls->L[r * m + r];
    }
}

/* -------------------------------------------------------------------------------------
 * Pulse search (encoder)
 * ------------------------------------------------------------------------------------- */
typedef struct {
    int lsf[ENV_MAX_PARTS], gain;
    int T, phase, train_amp;
    int pos[MAX_PULSES], amp[MAX_PULSES];
} Frame;

/* Atom j of the frame: Lw * B[:, j]. */
static void atom(const Pulses *s, int j, double *out) {
    /* B_kj = sqrt(2/N) cos((k + 1/2) th) win_j, th = pi (j + 1/2 + N/2) / N, by the
     * recurrence cos((k + 1) th) = 2 cos th cos(k th) - cos((k - 1) th) on half steps */
    int N = s->N;
    double th = M_PI * (j + 0.5 + s->shift) / N, c2 = 2 * cos(th), amp = sqrt(2.0 / N) * s->pwin[j];
    double prev = cos(-0.5 * th), cur = cos(0.5 * th);
    for (int k = 0; k < N; k++) {
        out[k] = s->Lw[k] * amp * cur;
        double next = c2 * cur - prev;
        prev = cur, cur = next;
    }
}

/* The train atom: Lw * B (1 at phase, phase + T, ...). */
static void train_atom(const Pulses *s, int T, int phase, double *out) {
    double u[1280] = {0};
    for (int p = phase; p < s->P; p += T) u[p] = 1;
    basis(s, u, out);
    for (int k = 0; k < s->N; k++) out[k] *= s->Lw[k];
}

/* The train with the best correlation: a rough score for every (T, phase) with cross
 * terms left out, then the exact score for the 16 best. */
static void search_train(Pulses *s, int *T_out, int *phase_out) {
    int N = s->N, P = s->P, count = 0;
    double *score = s->t_score;
    int *index = s->t_index;

    for (int T = s->t_min; T < s->t_min + (1 << s->t_bits); T++)
        for (int ph = 0; ph < T; ph++) {
            double c = 0, nrm = 0;
            for (int p = ph; p < P; p += T) c += s->corr[p], nrm += s->norm[p];
            score[count++] = c * c / nrm;
        }

    int top[TOP_TRAINS]; /* indices of the largest rough scores, largest first */
    int n_top = 0;
    for (int i = 0; i < count; i++) {
        int at = n_top;
        while (at > 0 && score[i] > score[top[at - 1]]) at--;
        if (at >= TOP_TRAINS) continue;
        if (n_top < TOP_TRAINS) n_top++;
        memmove(top + at + 1, top + at, sizeof(int) * (n_top - 1 - at));
        top[at] = i;
    }
    (void)index;

    double best = -1, *e = s->y;
    for (int t = 0; t < n_top; t++) {
        int i = top[t], T = s->t_min, ph = i;
        while (ph >= T) ph -= T, T++;
        train_atom(s, T, ph, e);
        double c = dot(s->Xw, e, N), sc = c * c / (dot(e, e, N) + 1e-12);
        if (sc > best) best = sc, *T_out = T, *phase_out = ph;
    }
}

/* Matching pursuit: the train, then K pulses, refitting all amplitudes at each step. */
static void pursuit(Pulses *s, Frame *f, double *amp) {
    int N = s->N, P = s->P, K = s->K;
    double *atoms = s->atoms, *v = s->y;
    unsigned char taken[1280] = {0};

    for (int k = 0; k < N; k++) v[k] = s->Xw[k] * s->Lw[k];
    basis_t(s, v, s->corr); /* corr_j = Xw . A_j */
    for (int k = 0; k < N; k++) v[k] = s->Lw[k] * s->Lw[k];
    column_norms(s, v, s->norm);
    for (int n = 0; n < P; n++) s->norm[n] += 1e-12;

    search_train(s, &f->T, &f->phase);
    train_atom(s, f->T, f->phase, atoms);

    int m = 1;
    LeastSquares ls = {0};
    least_squares_add(&ls, atoms, N, s->Xw, amp);
    for (int i = 0; i < K; i++) {
        for (int k = 0; k < N; k++) s->r[k] = s->Xw[k] - amp[0] * atoms[k];
        for (int a = 1; a < m; a++)
            for (int k = 0; k < N; k++) s->r[k] -= amp[a] * atoms[(size_t)a * N + k];
        for (int k = 0; k < N; k++) v[k] = s->r[k] * s->Lw[k];
        basis_t(s, v, s->corr);

        int j = 0;
        double best = -INFINITY;
        for (int n = 0; n < P; n++) {
            double sc = taken[n] ? -1.0 : s->corr[n] * s->corr[n] / s->norm[n];
            if (sc > best) best = sc, j = n;
        }
        taken[j] = 1;
        f->pos[i] = j;
        atom(s, j, atoms + (size_t)m * N);
        m++;
        least_squares_add(&ls, atoms, N, s->Xw, amp);
    }
}

/* LPC of the windowed 2N samples at raw -> LSF indices. */
static void encode_envelope(Pulses *s, const double *raw, int *lsf) {
    double k[ORDER];
    for (int n = 0; n < 2 * s->N; n++) s->y[n] = raw[n] * s->win[n];
    envelope_analyze(&s->env, s->y, k);
    envelope_encode(&s->env, k, lsf);
}

/* Gain and pulses of the 2N samples at raw, given the decoder's predictor a. */
static void encode_frame(Pulses *s, const double *raw, const double *a, Frame *f) {
    int N = s->N;
    double amp[MAX_PULSES + 1];

    for (int n = 0; n < 2 * N; n++) s->y[n] = raw[n] * s->win[n];
    mdct_forward(s->dct, s->y, s->X);
    envelope_curve(&s->env, a, s->E);
    if (s->v2) { /* compand the flat spectrum U = X / E */
        for (int i = 0; i < N; i++) s->X[i] /= s->E[i];
        power_law(s->X, N, ALPHA);
        for (int i = 0; i < N; i++) s->X[i] *= s->E[i];
    }

    /* gain of the flat spectrum, perceptual weight */
    double u2 = 0, wsum = 0;
    for (int i = 0; i < N; i++) u2 += (s->X[i] / s->E[i]) * (s->X[i] / s->E[i]);
    double g = s->gain[gain_index(s, sqrt(u2 / N) + 1e-9)];
    for (int i = 0; i < N; i++) {
        s->w[i] = 1 / sqrt(s->E[i]) * (s->v2 ? s->density[i] : 1);
        wsum += s->w[i];
    }
    for (int i = 0; i < N; i++) {
        s->w[i] /= wsum / N;
        s->Xw[i] = s->X[i] * s->w[i];
        s->Lw[i] = g * s->E[i] * s->w[i];
    }

    pursuit(s, f, amp);

    /* amplitudes relative to the largest, then the best common scale */
    double top = 0;
    for (int i = 0; i <= s->K; i++) top = fmax(top, fabs(amp[i]));
    int idx[MAX_PULSES + 1];
    for (int i = 0; i <= s->K; i++) idx[i] = midrise_index(amp[i] / (top + 1e-12), AMP_BITS, amp_step());
    double *shape = s->r;
    for (int k2 = 0; k2 < N; k2++) {
        double v = 0;
        for (int i = 0; i <= s->K; i++) v += amp_level(idx[i]) * s->atoms[(size_t)i * N + k2];
        shape[k2] = v;
    }
    double scale = dot(s->Xw, shape, N) / (dot(shape, shape, N) + 1e-12);
    f->gain = gain_index(s, scale * g);
    f->train_amp = idx[0];
    for (int i = 0; i < s->K; i++) f->amp[i] = idx[i + 1];
}

/* -------------------------------------------------------------------------------------
 * Wire format
 * ------------------------------------------------------------------------------------- */
static void put_lsf(const Pulses *s, const Frame *f, BitWriter *w) {
    for (int i = 0; i < s->env.parts; i++) bits_put(w, f->lsf[i], ENV_PART_BITS);
}

static void get_lsf(const Pulses *s, BitReader *r, Frame *f) {
    for (int i = 0; i < s->env.parts; i++) f->lsf[i] = (int)bits_get(r, ENV_PART_BITS);
}

/* The train and the pulses (what follows the envelope and the gain). */
static void put_pulses(const Pulses *s, const Frame *f, BitWriter *w) {
    bits_put(w, f->T - s->t_min, s->t_bits);
    bits_put(w, f->phase, s->phase_bits);
    bits_put(w, f->train_amp, AMP_BITS);

    int order[MAX_PULSES], pos[MAX_PULSES];
    for (int i = 0; i < s->K; i++) order[i] = i;
    for (int i = 1; i < s->K; i++) /* amplitudes follow the sorted positions */
        for (int j = i; j > 0 && f->pos[order[j]] < f->pos[order[j - 1]]; j--) {
            int t = order[j];
            order[j] = order[j - 1], order[j - 1] = t;
        }
    for (int i = 0; i < s->K; i++) pos[i] = f->pos[order[i]];
    combinadic_put(w, &s->binom, pos, s->K);
    for (int i = 0; i < s->K; i++) bits_put(w, f->amp[order[i]], AMP_BITS);
}

static void get_pulses(const Pulses *s, BitReader *r, Frame *f) {
    f->T = s->t_min + (int)bits_get(r, s->t_bits);
    f->phase = (int)bits_get(r, s->phase_bits);
    if (f->phase >= f->T) f->phase = f->T - 1;
    f->train_amp = (int)bits_get(r, AMP_BITS);
    combinadic_get(r, &s->binom, f->pos, s->K);
    for (int i = 0; i < s->K; i++) f->amp[i] = (int)bits_get(r, AMP_BITS);
}

static int pack(const Pulses *s, const Frame *f, uint8_t *out) {
    BitWriter w = {out, 0};
    put_lsf(s, f, &w);
    bits_put(&w, f->gain, GAIN_BITS);
    put_pulses(s, f, &w);
    return bits_bytes(&w);
}

static void unpack(const Pulses *s, const uint8_t *in, int size, Frame *f) {
    BitReader r = {in, 0, size * 8};
    get_lsf(s, &r, f);
    f->gain = (int)bits_get(&r, GAIN_BITS);
    get_pulses(s, &r, f);
}

/* Pairs (2 kbps): LSF of the second frame | gain 6 | change of the second gain 4 | the two
 * frames' pulses. The first frame gets the LSFs halfway to the previous pair's. */
#define STEP_BITS 4
#define STEP_MIN (-9)

static void pair_predictors(const Pulses *s, const int *lsf, double *prev, int *started, double a[2][ORDER]) {
    double w[ORDER], mid[ORDER];
    envelope_lsf(&s->env, lsf, w);
    for (int i = 0; i < s->env.order; i++) {
        mid[i] = *started ? (prev[i] + w[i]) / 2 : w[i];
        prev[i] = w[i];
    }
    *started = 1;
    envelope_from_lsf(&s->env, mid, a[0]);
    envelope_from_lsf(&s->env, w, a[1]);
}

static int encode_pair(Pulses *s, uint8_t *out) {
    Frame f[2];
    double a[2][ORDER];
    encode_envelope(s, s->raw + s->N, f[1].lsf);
    pair_predictors(s, f[1].lsf, s->enc_lsf, &s->enc_started, a);
    for (int i = 0; i < 2; i++) encode_frame(s, s->raw + i * s->N, a[i], &f[i]);
    int step = f[1].gain - f[0].gain - STEP_MIN;
    step = step < 0 ? 0 : step > (1 << STEP_BITS) - 1 ? (1 << STEP_BITS) - 1 : step;

    BitWriter w = {out, 0};
    put_lsf(s, &f[1], &w);
    bits_put(&w, f[0].gain, GAIN_BITS);
    bits_put(&w, step, STEP_BITS);
    for (int i = 0; i < 2; i++) put_pulses(s, &f[i], &w);
    return bits_bytes(&w);
}

/* -------------------------------------------------------------------------------------
 * Codec interface
 * ------------------------------------------------------------------------------------- */
static int pulses_encode(Codec *c, const float *pcm, uint8_t *out) {
    Pulses *s = (Pulses *)c;
    int N = s->N, M = c->frame; /* M = 2N for pairs */
    Frame f;
    double a[ORDER];
    for (int n = 0; n < N; n++) s->raw[n] = s->prev_in[n], s->prev_in[n] = pcm[M - N + n];
    for (int n = 0; n < M; n++) s->raw[N + n] = pcm[n];
    if (s->pair) return encode_pair(s, out);
    encode_envelope(s, s->raw, f.lsf);
    envelope_decode(&s->env, f.lsf, a); /* the encoder works with the decoder's envelope */
    encode_frame(s, s->raw, a, &f);
    return pack(s, &f, out);
}

/* The flat spectrum V = B p of a decoded frame (expanded again in version 2). */
static void flat_spectrum(Pulses *s, const Frame *f, double *V) {
    memset(s->p, 0, sizeof(double) * s->P);
    for (int n = f->phase; n < s->P; n += f->T) s->p[n] += amp_level(f->train_amp);
    for (int i = 0; i < s->K; i++) s->p[f->pos[i]] += amp_level(f->amp[i]);
    basis(s, s->p, V);
    if (s->v2) power_law(V, s->N, 1 / ALPHA); /* expand */
}

/* X = g E V of a decoded frame. */
static void synthesize(Pulses *s, const Frame *f, double *X) {
    double a[ORDER];
    envelope_decode(&s->env, f->lsf, a);
    envelope_curve(&s->env, a, s->E);
    flat_spectrum(s, f, X);
    for (int k = 0; k < s->N; k++) X[k] *= s->gain[f->gain] * s->E[k];
}

int pulses_spectra(Codec *c, const uint8_t *in, int size, PulseSpectrum *out) {
    Pulses *s = (Pulses *)c;
    int frames = s->pair ? 2 : 1;
    Frame f[2];
    double a[2][ORDER];
    BitReader r = {in, 0, size * 8};
    if (size < (c->frame_bits + 7) / 8) return 0;
    if (s->pair) {
        get_lsf(s, &r, &f[1]);
        pair_predictors(s, f[1].lsf, s->dec_lsf, &s->dec_started, a);
        f[0].gain = (int)bits_get(&r, GAIN_BITS);
        int top = (1 << GAIN_BITS) - 1, g = f[0].gain + (int)bits_get(&r, STEP_BITS) + STEP_MIN;
        f[1].gain = g < 0 ? 0 : g > top ? top : g;
        for (int i = 0; i < 2; i++) get_pulses(s, &r, &f[i]);
    } else {
        unpack(s, in, size, &f[0]);
        envelope_decode(&s->env, f[0].lsf, a[0]);
    }
    for (int i = 0; i < frames; i++) {
        envelope_curve(&s->env, a[i], out[i].E);
        flat_spectrum(s, &f[i], out[i].V);
        out[i].log_gain = s->log_gain[f[i].gain];
    }
    return frames;
}

static void pulses_decode(Codec *c, const uint8_t *in, int size, float *pcm) {
    Pulses *s = (Pulses *)c;
    int N = s->N;
    if (in && size > 0) {
        Frame f;
        unpack(s, in, size, &f);
        synthesize(s, &f, s->last_X);
    } else { /* lost: the last spectrum, fading */
        for (int k = 0; k < N; k++) s->last_X[k] *= 0.5;
    }
    mdct_transpose(s->dct, s->last_X, s->y); /* inverse MDCT */
    for (int n = 0; n < 2 * N; n++) s->y[n] *= s->win[n];
    for (int n = 0; n < N; n++) {
        pcm[n] = (float)(s->overlap[n] + s->y[n]);
        s->overlap[n] = s->y[N + n];
    }
}

static void pulses_destroy(Codec *c) {
    Pulses *s = (Pulses *)c;
    binomials_free(&s->binom);
    dct4_destroy(s->dct);
    fft_destroy(s->fft_n);
    double *bufs[] = {s->win, s->pwin, s->density, s->prev_in, s->overlap, s->last_X, s->raw, s->X, s->E,
                      s->w, s->Lw, s->Xw, s->corr, s->norm, s->atoms, s->r, s->p, s->y,
                      s->t_score};
    for (size_t i = 0; i < sizeof bufs / sizeof *bufs; i++) free(bufs[i]);
    free(s->t_index);
    free(s);
}

/* ceil(log2 x) for x >= 1 */
static int ceil_log2(int x) {
    int b = 0;
    while ((1 << b) < x) b++;
    return b;
}

static int pulse_bits(const Pulses *s, int K) {
    int head = s->t_bits + s->phase_bits + AMP_BITS;
    return head + combinadic_bits(&s->binom, s->P, K) + K * AMP_BITS;
}

static Codec *create(int rate, int bps, int v2, const PulseOptions *opt);

/* v2: 0 for the pulse coder of the write-up, 1 for version 2 (see the top). */
Codec *pulses_create(int rate, int bps, int v2) { return create(rate, bps, v2, NULL); }

Codec *pulses_create_with(int rate, int bps, const PulseOptions *opt) { return create(rate, bps, 1, opt); }

static Codec *create(int rate, int bps, int v2, const PulseOptions *opt) {
    /* trained tables: 16 kHz, and 24 kHz for version 2 (order-16 envelope) */
    if (rate != 16000 && !(v2 && rate == 24000)) return NULL;
    Pulses *s = calloc(1, sizeof *s);
    int N = rate / 50, P = v2 ? N : 2 * N; /* 20 ms frames */
    s->N = N, s->P = P, s->v2 = v2, s->shift = v2 ? 0 : N / 2.0;
    s->t_min = 40, s->t_bits = 8;
    s->phase_bits = ceil_log2(s->t_min + (1 << s->t_bits));
    envelope_init(&s->env, N, rate);
    if (opt) {
        s->t_min = opt->t_min, s->pair = opt->pair;
        s->phase_bits = ceil_log2(s->t_min + (1 << s->t_bits));
        if (opt->parts) envelope_two_stage(&s->env, opt->parts, opt->sizes, opt->books);
    }

    int n_gain = 1 << GAIN_BITS; /* log-uniform on [1e-5, 100], as torch.linspace */
    double lo = log(1e-5), hi = log(100.0), step = (hi - lo) / (n_gain - 1);
    for (int i = 0; i < n_gain; i++) {
        s->log_gain[i] = i < n_gain / 2 ? lo + step * i : hi - step * (n_gain - 1 - i);
        s->gain[i] = exp(s->log_gain[i]);
    }

    s->win = malloc(sizeof(double) * 2 * N);
    for (int n = 0; n < 2 * N; n++) s->win[n] = sin(M_PI * (n + 0.5) / (2 * N));
    s->pwin = malloc(sizeof(double) * P);
    for (int n = 0; n < P; n++) s->pwin[n] = v2 ? 1 : s->win[n];
    s->density = malloc(sizeof(double) * N);
    { /* Bark density dz/df at the bin centres, mean 1, to the power BARK */
        double df = (double)rate / (2 * N), mean = 0;
        for (int k = 0; k < N; k++) {
            double f = (k + 0.5) * df;
            s->density[k] = (bark(f + df / 2) - bark(f - df / 2)) / df;
            mean += s->density[k] / N;
        }
        for (int k = 0; k < N; k++) s->density[k] = pow(s->density[k] / mean, BARK);
    }
    s->dct = dct4_create(N);
    s->fft_n = fft_create(N);

    int k_cap = P / 2 < MAX_PULSES ? P / 2 : MAX_PULSES;
    binomials_init(&s->binom, P, k_cap);
    int side = s->env.bits + GAIN_BITS;
    int free_bits = (int)((long)bps * N / rate) - side;
    int K = 0;
    while (!s->pair && K < k_cap && pulse_bits(s, K + 1) <= free_bits) K++;
    s->K = K;

    s->prev_in = calloc(N, sizeof(double));
    s->overlap = calloc(N, sizeof(double));
    s->last_X = calloc(N, sizeof(double));
    s->raw = calloc(3 * N, sizeof(double));
    s->X = calloc(N, sizeof(double));
    s->E = calloc(N, sizeof(double));
    s->w = calloc(N, sizeof(double));
    s->Lw = calloc(N, sizeof(double));
    s->Xw = calloc(N, sizeof(double));
    s->corr = calloc(P, sizeof(double));
    s->norm = calloc(P, sizeof(double));
    s->atoms = calloc((size_t)(MAX_PULSES + 1) * N, sizeof(double));
    s->r = calloc(N, sizeof(double));
    s->p = calloc(P, sizeof(double));
    s->y = calloc(2 * N, sizeof(double));
    int trains = 0;
    for (int T = s->t_min; T < s->t_min + (1 << s->t_bits); T++) trains += T;
    s->t_score = calloc(trains, sizeof(double));
    s->t_index = calloc(trains, sizeof(int));

    Codec *c = &s->base;
    c->kind = v2 ? CODEC_PULSES_V2 : CODEC_PULSES, c->rate = rate, c->bps = bps;
    c->frame = N, c->delay = N;
    c->frame_bits = s->env.bits + GAIN_BITS + pulse_bits(s, K);
    if (s->pair) { /* one packet per two frames */
        c->frame = 2 * N;
        c->frame_bits = s->env.bits + GAIN_BITS + STEP_BITS + 2 * pulse_bits(s, 0);
    }
    c->max_bytes = (c->frame_bits + 7) / 8;
    c->encode = pulses_encode, c->decode = pulses_decode, c->destroy = pulses_destroy;
    return c;
}
