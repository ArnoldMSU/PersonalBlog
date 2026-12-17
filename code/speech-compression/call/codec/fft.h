/* Fast transforms for the pulse coder: a mixed-radix FFT (any size made of 2, 3 and 5),
 * the DCT-IV through it, and the MDCT as a fold plus a DCT-IV.
 *
 * With C the MDCT matrix (N x 2N, as codecflow's _mdct_mats) and D the orthonormal
 * DCT-IV (N x N):  C x = D fold(x)  and  C^T v = unfold(D v).
 */
#ifndef FFT_H
#define FFT_H

typedef struct {
    double re, im;
} Complex;

typedef struct FFT FFT;

FFT *fft_create(int n); /* n = 2^a 3^b 5^c */
void fft_destroy(FFT *f);
/* out = sum_k in_k e^{-+ 2 pi i k m / n} (sign -1: forward); no scaling. */
void fft_run(const FFT *f, const Complex *in, Complex *out, int sign);

typedef struct DCT4 DCT4;

DCT4 *dct4_create(int n); /* n even, n / 2 = 2^a 3^b 5^c */
void dct4_destroy(DCT4 *d);
void dct4_run(const DCT4 *d, const double *x, double *y); /* y = D x */

/* MDCT of 2N samples to N coefficients, and its transpose (no window). */
void mdct_forward(const DCT4 *d, const double *x, double *X);
void mdct_transpose(const DCT4 *d, const double *X, double *x);

#endif
