/* The pulse coder's inside, for the neural codec (neural.c): it sends the same frames and
 * replaces the decoder, so it needs what a frame says and not the waveform. */
#ifndef PULSES_H
#define PULSES_H

#include "codec.h"

typedef struct {
    int t_min;                  /* shortest period of the pitch train, samples */
    int pair;                   /* 2 kbps: two frames per packet share one envelope */
    int parts, sizes[4];        /* two-stage LSF book (envelope.h); parts = 0: the default */
    const float *books[4];
} PulseOptions;

/* Version 2 of the pulse coder with other settings. Its `decode` is not for pairs. */
Codec *pulses_create_with(int rate, int bps, const PulseOptions *opt);

/* One decoded 20 ms frame: X_k = g E_k V_k. */
typedef struct {
    double E[480], V[480], log_gain;
} PulseSpectrum;

/* What a packet says, frame by frame (two for a pair). Returns the number of frames, 0 for
 * a packet that is too short. */
int pulses_spectra(Codec *c, const uint8_t *in, int size, PulseSpectrum *out);

#endif
