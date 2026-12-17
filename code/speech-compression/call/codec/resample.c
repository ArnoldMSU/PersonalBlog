/* Windowed-sinc resampler: see resample.h. */
#include "resample.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define HALF 16                  /* taps on each side */
#define PHASES 256
#define HISTORY (2 * HALF + 8192) /* room for one input block plus the taps */

struct Resampler {
    double step;                        /* input samples per output sample */
    double t;                           /* next output position, in input samples */
    float table[(PHASES + 1) * 2 * HALF];
    float buf[HISTORY];
    int len;                            /* samples in buf; buf[0] is input index `base` */
};

static double bessel_i0(double x) {
    double s = 1, term = 1;
    for (int k = 1; k < 30; k++) term *= (x / (2 * k)) * (x / (2 * k)), s += term;
    return s;
}

Resampler *resampler_create(int in_rate, int out_rate) {
    Resampler *r = calloc(1, sizeof *r);
    r->step = (double)in_rate / out_rate;
    double cutoff = 0.95 * fmin(1.0, (double)out_rate / in_rate), beta = 8.0;
    for (int p = 0; p <= PHASES; p++) {
        double frac = (double)p / PHASES, sum = 0;
        float *row = r->table + p * 2 * HALF;
        for (int i = 0; i < 2 * HALF; i++) {
            double x = i - (HALF - 1) - frac; /* distance from the output point */
            double s = x == 0 ? 1 : sin(M_PI * cutoff * x) / (M_PI * cutoff * x);
            double w = x / HALF, kaiser = fabs(w) >= 1 ? 0 : bessel_i0(beta * sqrt(1 - w * w)) / bessel_i0(beta);
            row[i] = (float)(cutoff * s * kaiser);
            sum += row[i];
        }
        for (int i = 0; i < 2 * HALF; i++) row[i] = (float)(row[i] / sum);
    }
    r->len = 2 * HALF; /* zeros before the start */
    r->t = HALF - 1;
    return r;
}

void resampler_destroy(Resampler *r) { free(r); }

int resampler_run(Resampler *r, const float *in, int n, float *out) {
    int count = 0;
    while (n > 0) {
        int take = n < HISTORY - r->len ? n : HISTORY - r->len;
        memcpy(r->buf + r->len, in, sizeof(float) * take);
        r->len += take, in += take, n -= take;

        while (r->t + HALF + 1 < r->len) {
            int i0 = (int)floor(r->t);
            double frac = (r->t - i0) * PHASES;
            int p = (int)frac;
            double a = frac - p;
            const float *t0 = r->table + p * 2 * HALF, *t1 = t0 + 2 * HALF;
            const float *x = r->buf + i0 - (HALF - 1);
            double acc = 0;
            for (int i = 0; i < 2 * HALF; i++) acc += x[i] * ((1 - a) * t0[i] + a * t1[i]);
            out[count++] = (float)acc;
            r->t += r->step;
        }
        int drop = (int)floor(r->t) - (HALF - 1); /* keep what the next taps need */
        if (drop > 0) {
            memmove(r->buf, r->buf + drop, sizeof(float) * (r->len - drop));
            r->len -= drop, r->t -= drop;
        }
    }
    return count;
}
