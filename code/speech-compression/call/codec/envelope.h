/* The spectral envelope shared by the MDCT-LPC coders (pulses.c, bins.c): an order-10
 * LPC fitted on the windowed 2N samples of a frame, sent as 10 LSFs with a split VQ
 * (3 + 3 + 4 values, 10 bits each), and E_k = 1 / |A(e^{jw_k})| at the N bin frequencies
 * w_k = pi (k + 1/2) / N. */
#ifndef ENVELOPE_H
#define ENVELOPE_H

#define ENV_ORDER 10
#define ENV_BITS 30

typedef struct {
    int N;
    const float *books[3];
    double lag_window[ENV_ORDER + 1];
} Envelope;

void envelope_init(Envelope *e, int N, int rate);

/* Reflection coefficients of 2N windowed samples (white-noise floor, lag window). */
void envelope_analyze(const Envelope *e, const double *windowed, double *k);

void envelope_encode(const Envelope *e, const double *k, int *idx);

/* The decoder's predictor from the three indices. */
void envelope_decode(const Envelope *e, const int *idx, double *a);

/* E_k from a predictor. */
void envelope_curve(const Envelope *e, const double *a, double *E);

#endif
