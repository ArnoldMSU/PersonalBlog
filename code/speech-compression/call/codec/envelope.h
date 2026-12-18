/* The spectral envelope shared by the MDCT-LPC coders (pulses.c, bins.c): an LPC fitted
 * on the windowed 2N samples of a frame, sent as LSFs with a split VQ (10 bits per part),
 * and E_k = 1 / |A(e^{jw_k})| at the N bin frequencies w_k = pi (k + 1/2) / N.
 *
 *     16 kHz: order 10, 3 + 3 + 4 values (30 bits)
 *     24 kHz: order 16, 4 + 4 + 4 + 4 values (40 bits) */
#ifndef ENVELOPE_H
#define ENVELOPE_H

#define ENV_MAX_ORDER 16
#define ENV_MAX_PARTS 4
#define ENV_PART_BITS 10

typedef struct {
    int N, order, parts, bits;
    int sizes[ENV_MAX_PARTS];
    const float *books[ENV_MAX_PARTS];
    double lag_window[ENV_MAX_ORDER + 1];
} Envelope;

/* rate 16000 or 24000 (the rates with trained codebooks). */
void envelope_init(Envelope *e, int N, int rate);

/* Reflection coefficients of 2N windowed samples (white-noise floor, lag window). */
void envelope_analyze(const Envelope *e, const double *windowed, double *k);

void envelope_encode(const Envelope *e, const double *k, int *idx);

/* The decoder's predictor from the indices. */
void envelope_decode(const Envelope *e, const int *idx, double *a);

/* E_k from a predictor. */
void envelope_curve(const Envelope *e, const double *a, double *E);

#endif
