/* The spectral envelope shared by the MDCT-LPC coders (pulses.c, bins.c): an LPC fitted
 * on the windowed 2N samples of a frame, sent as LSFs with a split VQ (10 bits per part),
 * and E_k = 1 / |A(e^{jw_k})| at the N bin frequencies w_k = pi (k + 1/2) / N.
 *
 *     16 kHz: order 10, 3 + 3 + 4 values (30 bits)
 *     24 kHz: order 16, 4 + 4 + 4 + 4 values (40 bits)
 *
 * The neural codec at 24 kHz uses a two-stage book instead (envelope_two_stage): one entry
 * for all 16 LSFs, then one per part of what is left, with the 8 nearest first entries all
 * tried and errors weighted by how close the neighbouring LSFs are. */
#ifndef ENVELOPE_H
#define ENVELOPE_H

#define ENV_MAX_ORDER 16
#define ENV_MAX_PARTS 4
#define ENV_PART_BITS 10

typedef struct {
    int N, order, parts, bits;
    int two_stage; /* books[0] spans all LSFs, books[1..] correct it part by part */
    int sizes[ENV_MAX_PARTS];
    const float *books[ENV_MAX_PARTS];
    double lag_window[ENV_MAX_ORDER + 1];
} Envelope;

/* rate 16000 or 24000 (the rates with trained codebooks). */
void envelope_init(Envelope *e, int N, int rate);

/* Switches to a two-stage book: books[0] of 1024 x order, then `parts` - 1 correction books
 * of 1024 x sizes[i]. The tables stay the caller's. */
void envelope_two_stage(Envelope *e, int parts, const int *sizes, const float *const *books);

/* Reflection coefficients of 2N windowed samples (white-noise floor, lag window). */
void envelope_analyze(const Envelope *e, const double *windowed, double *k);

void envelope_encode(const Envelope *e, const double *k, int *idx);

/* The decoded LSFs (sorted, at least 0.01 rad apart) from the indices, and the predictor
 * from LSFs: envelope_decode is one after the other. */
void envelope_lsf(const Envelope *e, const int *idx, double *w);
void envelope_from_lsf(const Envelope *e, const double *w, double *a);

/* The decoder's predictor from the indices. */
void envelope_decode(const Envelope *e, const int *idx, double *a);

/* E_k from a predictor. */
void envelope_curve(const Envelope *e, const double *a, double *E);

#endif
