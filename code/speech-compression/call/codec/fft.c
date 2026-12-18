/* Mixed-radix FFT, DCT-IV and MDCT: see fft.h. */
#include "fft.h"

#include <math.h>
#include <stdlib.h>

struct FFT {
    int n;
    Complex *tw; /* e^{-2 pi i k / n} */
};

FFT *fft_create(int n) {
    FFT *f = malloc(sizeof *f);
    f->n = n;
    f->tw = malloc(sizeof(Complex) * n);
    for (int k = 0; k < n; k++) f->tw[k] = (Complex){cos(2 * M_PI * k / n), -sin(2 * M_PI * k / n)};
    return f;
}

void fft_destroy(FFT *f) {
    free(f->tw);
    free(f);
}

static int factor(int n) {
    for (int p = 2; p <= 5; p++)
        if (n % p == 0) return p;
    return n; /* a prime above 5: plain DFT */
}

/* Decimation in time: p sub-transforms of the samples q, q + p, ..., then butterflies. */
static void rec(const FFT *f, const Complex *in, int stride, Complex *out, int n, int sign) {
    if (n == 1) {
        out[0] = in[0];
        return;
    }
    int p = factor(n), m = n / p, step = f->n / n;
    for (int q = 0; q < p; q++) rec(f, in + q * stride, stride * p, out + q * m, m, sign);
    if (p == 2) { /* the common case, without the general loop: a +- w b */
        for (int k = 0; k < m; k++) {
            Complex w = f->tw[(long)k * step], a = out[k], b = out[m + k];
            double wi = sign < 0 ? w.im : -w.im;
            double tr = b.re * w.re - b.im * wi, ti = b.re * wi + b.im * w.re;
            out[k] = (Complex){a.re + tr, a.im + ti};
            out[m + k] = (Complex){a.re - tr, a.im - ti};
        }
        return;
    }
    Complex tmp[5];
    for (int k = 0; k < m; k++) {
        for (int q = 0; q < p; q++) tmp[q] = out[q * m + k];
        for (int r = 0; r < p; r++) {
            double re = 0, im = 0;
            for (int q = 0; q < p; q++) {
                Complex w = f->tw[(long)q * (k + r * m) % n * step];
                double wi = sign < 0 ? w.im : -w.im;
                re += tmp[q].re * w.re - tmp[q].im * wi;
                im += tmp[q].re * wi + tmp[q].im * w.re;
            }
            out[r * m + k] = (Complex){re, im};
        }
    }
}

void fft_run(const FFT *f, const Complex *in, Complex *out, int sign) { rec(f, in, 1, out, f->n, sign); }

/* -------------------------------------------------------------------------------------
 * DCT-IV through an FFT of half the size
 * ------------------------------------------------------------------------------------- */
struct DCT4 {
    int n;
    FFT *fft;
    Complex *pre, *post; /* e^{-i pi (m + 1/4) / n} and e^{-i pi m / n} */
};

DCT4 *dct4_create(int n) {
    DCT4 *d = malloc(sizeof *d);
    int h = n / 2;
    d->n = n, d->fft = fft_create(h);
    d->pre = malloc(sizeof(Complex) * h), d->post = malloc(sizeof(Complex) * h);
    for (int m = 0; m < h; m++) {
        d->pre[m] = (Complex){cos(M_PI * (m + 0.25) / n), -sin(M_PI * (m + 0.25) / n)};
        d->post[m] = (Complex){cos(M_PI * m / n), -sin(M_PI * m / n)};
    }
    return d;
}

void dct4_destroy(DCT4 *d) {
    fft_destroy(d->fft);
    free(d->pre), free(d->post), free(d);
}

void dct4_run(const DCT4 *d, const double *x, double *y) {
    int n = d->n, h = n / 2;
    Complex z[1024], Z[1024];
    double scale = sqrt(2.0 / n);
    for (int m = 0; m < h; m++) {
        double a = x[2 * m], b = x[n - 1 - 2 * m];
        z[m] = (Complex){a * d->pre[m].re - b * d->pre[m].im, a * d->pre[m].im + b * d->pre[m].re};
    }
    fft_run(d->fft, z, Z, -1);
    for (int m = 0; m < h; m++) {
        double re = Z[m].re * d->post[m].re - Z[m].im * d->post[m].im;
        double im = Z[m].re * d->post[m].im + Z[m].im * d->post[m].re;
        y[2 * m] = scale * re, y[n - 1 - 2 * m] = -scale * im;
    }
}

/* -------------------------------------------------------------------------------------
 * MDCT = fold + DCT-IV
 * ------------------------------------------------------------------------------------- */
void mdct_forward(const DCT4 *d, const double *x, double *X) {
    int N = d->n;
    double u[1024];
    for (int m = 0; m < N; m++)
        u[m] = (m >= N / 2 ? x[m - N / 2] : -x[m + 3 * N / 2]) - x[3 * N / 2 - 1 - m];
    dct4_run(d, u, X);
}

void mdct_transpose(const DCT4 *d, const double *X, double *x) {
    int N = d->n;
    double u[1024];
    dct4_run(d, X, u);
    for (int n = 0; n < N / 2; n++) x[n] = u[n + N / 2];
    for (int n = N / 2; n < 3 * N / 2; n++) x[n] = -u[3 * N / 2 - 1 - n];
    for (int n = 3 * N / 2; n < 2 * N; n++) x[n] = -u[n - 3 * N / 2];
}
