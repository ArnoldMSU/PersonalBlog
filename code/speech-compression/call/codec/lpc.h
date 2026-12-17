/* Linear prediction helpers, the same maths as codecflow/dsp.py.
 *
 * Conventions as there: the predictor is s_n ~ sum_i a_i s_{n-i}, so
 * A(z) = 1 - sum_i a_i z^-i; reflection coefficients k come out of Levinson-Durbin.
 */
#ifndef LPC_H
#define LPC_H

#define LPC_MAX_ORDER 16

/* r_l = sum_n x_n x_{n+l}, l = 0..maxlag. */
void lpc_autocorr(const double *x, int n, int maxlag, double *r);

/* Levinson-Durbin: predictor a[order] and reflection k[order] from r[order + 1].
 * Returns the prediction error power. Either output may be NULL. */
double lpc_levinson(const double *r, int order, double *a, double *k);

/* Step-up (k -> a) and step-down (a -> k) recursions. */
void lpc_k_to_a(const double *k, int order, double *a);
void lpc_a_to_k(const double *a, int order, double *k);

/* Line spectral frequencies 0 < w_1 < ... < w_p < pi of A(z); p even. */
void lpc_a_to_lsf(const double *a, int order, double *w);
void lpc_lsf_to_a(const double *w, int order, double *a);

/* exp(-0.5 (2 pi width l / rate)^2), l = 0..order. */
void lpc_gaussian_lag_window(int order, int rate, double width, double *out);

#endif
