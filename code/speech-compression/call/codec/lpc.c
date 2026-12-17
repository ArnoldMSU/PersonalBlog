/* Linear prediction helpers: see lpc.h. */
#include "lpc.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

void lpc_autocorr(const double *x, int n, int maxlag, double *r) {
    for (int l = 0; l <= maxlag; l++) {
        double s = 0;
        for (int i = 0; i + l < n; i++) s += x[i] * x[i + l];
        r[l] = s;
    }
}

double lpc_levinson(const double *r, int order, double *a, double *k) {
    /* A(z) = 1 + sum_j c_j z^-j; c holds c_1..c_{i-1} */
    double c[LPC_MAX_ORDER + 1] = {0}, prev[LPC_MAX_ORDER + 1];
    double err = r[0] + 1e-12;

    for (int i = 1; i <= order; i++) {
        double acc = r[i];
        for (int j = 1; j < i; j++) acc += c[j] * r[i - j];
        double ki = -acc / err;
        memcpy(prev, c, sizeof c);
        for (int j = 1; j < i; j++) c[j] = prev[j] + ki * prev[i - j];
        c[i] = ki;
        if (k) k[i - 1] = ki;
        err *= 1 - ki * ki;
    }
    if (a)
        for (int j = 0; j < order; j++) a[j] = -c[j + 1];
    return err;
}

void lpc_k_to_a(const double *k, int order, double *a) {
    double c[LPC_MAX_ORDER + 1] = {0}, prev[LPC_MAX_ORDER + 1];

    for (int i = 1; i <= order; i++) {
        memcpy(prev, c, sizeof c);
        for (int j = 1; j < i; j++) c[j] = prev[j] + k[i - 1] * prev[i - j];
        c[i] = k[i - 1];
    }
    for (int j = 0; j < order; j++) a[j] = -c[j + 1];
}

void lpc_a_to_k(const double *a, int order, double *k) {
    double c[LPC_MAX_ORDER], prev[LPC_MAX_ORDER];

    for (int j = 0; j < order; j++) c[j] = -a[j];
    for (int m = order; m > 0; m--) {
        double km = c[m - 1];
        k[m - 1] = km;
        memcpy(prev, c, sizeof c);
        for (int j = 0; j < m - 1; j++)
            c[j] = (prev[j] - km * prev[m - 2 - j]) / (1 - km * km);
    }
}

/* -------------------------------------------------------------------------------------
 * Line spectral frequencies
 * ------------------------------------------------------------------------------------- */
/* P(z) = A(z) + z^-(p+1) A(1/z) and Q(z) = A(z) - z^-(p+1) A(1/z), with the trivial roots
 * z = -1 (of P) and z = 1 (of Q) divided out: two symmetric polynomials of degree p. */
static void sum_diff(const double *a, int p, double *P, double *Q) {
    double A[LPC_MAX_ORDER + 2] = {1};
    for (int i = 0; i < p; i++) A[i + 1] = -a[i];
    A[p + 1] = 0;

    P[0] = A[0] + A[p + 1];
    Q[0] = A[0] - A[p + 1];
    for (int i = 1; i <= p; i++) {
        P[i] = A[i] + A[p + 1 - i] - P[i - 1];
        Q[i] = A[i] - A[p + 1 - i] + Q[i - 1];
    }
}

/* A symmetric polynomial c_0..c_p on the unit circle, without its linear phase:
 * c_{p/2} + 2 sum_{i < p/2} c_i cos((p/2 - i) w). */
static double on_circle(const double *c, int p, double w) {
    int h = p / 2;
    double s = c[h];
    for (int i = 0; i < h; i++) s += 2 * c[i] * cos((h - i) * w);
    return s;
}

/* Zeros of on_circle() in (0, pi): a fine grid, then bisection. Returns the count. */
static int circle_roots(const double *c, int p, double *out) {
    enum { GRID = 4096 };
    int n = 0;
    double w0 = 0, f0 = on_circle(c, p, 0);

    for (int g = 1; g <= GRID && n < p / 2; g++) {
        double w1 = M_PI * g / GRID, f1 = on_circle(c, p, w1);
        if (f0 == 0 || (f0 < 0) != (f1 < 0)) {
            double lo = w0, hi = w1, flo = f0;
            for (int it = 0; it < 60; it++) {
                double mid = 0.5 * (lo + hi), fm = on_circle(c, p, mid);
                if ((fm < 0) == (flo < 0)) lo = mid, flo = fm;
                else hi = mid;
            }
            out[n++] = 0.5 * (lo + hi);
        }
        w0 = w1, f0 = f1;
    }
    return n;
}

static int cmp_double(const void *x, const void *y) {
    double a = *(const double *)x, b = *(const double *)y;
    return (a > b) - (a < b);
}

void lpc_a_to_lsf(const double *a, int order, double *w) {
    double P[LPC_MAX_ORDER + 1], Q[LPC_MAX_ORDER + 1];
    sum_diff(a, order, P, Q);
    int n = circle_roots(P, order, w);
    n += circle_roots(Q, order, w + n);
    for (; n < order; n++) w[n] = M_PI * (n + 1) / (order + 1); /* never for stable A */
    qsort(w, order, sizeof *w, cmp_double);
}

/* (1 + edge z^-1) prod_i (1 - 2 cos w_i z^-1 + z^-2): coefficients of z^0, z^-1, ... */
static int mul_pairs(const double *w, int count, int stride, double edge, double *c) {
    int len = 2;
    c[0] = 1, c[1] = edge;
    for (int i = 0; i < count; i++) {
        double t = -2 * cos(w[i * stride]);
        c[len] = 0, c[len + 1] = 0;
        for (int j = len + 1; j >= 0; j--) {
            double v = c[j];
            if (j >= 1) v += t * c[j - 1];
            if (j >= 2) v += c[j - 2];
            c[j] = v;
        }
        len += 2;
    }
    return len;
}

void lpc_lsf_to_a(const double *w, int order, double *a) {
    double P[LPC_MAX_ORDER + 4], Q[LPC_MAX_ORDER + 4];
    mul_pairs(w, order / 2, 2, 1.0, P);      /* first LSF is a root of P */
    mul_pairs(w + 1, order / 2, 2, -1.0, Q);
    for (int i = 0; i < order; i++) a[i] = -(P[i + 1] + Q[i + 1]) / 2;
}

void lpc_gaussian_lag_window(int order, int rate, double width, double *out) {
    for (int l = 0; l <= order; l++) {
        double v = 2 * M_PI * width / rate * l;
        out[l] = exp(-0.5 * v * v);
    }
}
