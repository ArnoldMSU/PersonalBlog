/* The spectral envelope of the MDCT-LPC coders (see envelope.h), as in codecflow's
 * DCTLPC: LPC -> LSF split VQ -> E_k. */
#include "envelope.h"

#include <math.h>
#include <stdlib.h>

#include "lpc.h"
#include "tables.h"

#define ORDER ENV_ORDER

static const int BOOK_SIZES[3] = {3, 3, 4};

void envelope_init(Envelope *e, int N, int rate) {
    e->N = N;
    e->books[0] = LSF_WB_0, e->books[1] = LSF_WB_1, e->books[2] = LSF_WB_2;
    lpc_gaussian_lag_window(ORDER, rate, 60.0, e->lag_window);
}

void envelope_analyze(const Envelope *e, const double *windowed, double *k) {
    double r[ORDER + 1];
    lpc_autocorr(windowed, 2 * e->N, ORDER, r);
    r[0] = r[0] * 1.0001 + 1e-9;
    for (int l = 0; l <= ORDER; l++) r[l] *= e->lag_window[l];
    lpc_levinson(r, ORDER, NULL, k);
}

void envelope_encode(const Envelope *s, const double *k, int *idx) {
    double kc[ORDER], a[ORDER], w[ORDER];
    for (int i = 0; i < ORDER; i++) kc[i] = k[i] < -0.9999 ? -0.9999 : (k[i] > 0.9999 ? 0.9999 : k[i]);
    lpc_k_to_a(kc, ORDER, a);
    lpc_a_to_lsf(a, ORDER, w);

    for (int part = 0, off = 0; part < 3; off += BOOK_SIZES[part++]) {
        int dim = BOOK_SIZES[part], best = 0;
        double best_d = INFINITY;
        for (int e = 0; e < 1024; e++) {
            const float *c = s->books[part] + e * dim;
            double d = 0;
            for (int j = 0; j < dim; j++) d += (w[off + j] - c[j]) * (w[off + j] - c[j]);
            if (d < best_d) best_d = d, best = e;
        }
        idx[part] = best;
    }
}

static int cmp_double(const void *x, const void *y) {
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}

/* Decoded predictor: the chosen entries, sorted and kept 0.01 rad apart. */
void envelope_decode(const Envelope *s, const int *idx, double *a) {
    const double gap = 0.01;
    double w[ORDER], k[ORDER];
    for (int part = 0, off = 0; part < 3; off += BOOK_SIZES[part++])
        for (int j = 0; j < BOOK_SIZES[part]; j++)
            w[off + j] = s->books[part][idx[part] * BOOK_SIZES[part] + j];
    qsort(w, ORDER, sizeof *w, cmp_double);
    if (w[0] < gap) w[0] = gap;
    for (int i = 1; i < ORDER; i++)
        if (w[i] < w[i - 1] + gap) w[i] = w[i - 1] + gap;
    for (int i = 0; i < ORDER; i++)
        if (w[i] > M_PI - gap) w[i] = M_PI - gap;
    lpc_lsf_to_a(w, ORDER, a);
    lpc_a_to_k(a, ORDER, k); /* as codecflow: the decoder sends k on to the envelope */
    lpc_k_to_a(k, ORDER, a);
}

void envelope_curve(const Envelope *s, const double *a, double *E) {
    for (int k = 0; k < s->N; k++) {
        double w = M_PI * (k + 0.5) / s->N, re = 1, im = 0;
        for (int l = 1; l <= ORDER; l++) re -= a[l - 1] * cos(w * l), im += a[l - 1] * sin(w * l);
        E[k] = 1 / sqrt(re * re + im * im);
    }
}

