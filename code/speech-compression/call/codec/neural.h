/* The neural codec: the pulse coder's frames at 2, 3, 6 and 8 kbps (pulses.h), decoded by
 * a 10M-parameter UNet (network.h) that corrects the excitation before the LPC synthesis
 * filter. It works at 8, 16 or 24 kHz; the trained weights come in a model file per rate.
 *
 * One 20 ms frame of N samples, 1 ms = N / 20 samples:
 *
 *   1. packet -> envelope E, flat pulse spectrum V, gain g (pulses_spectra)
 *   2. DSP decoder: waveform d = IMDCT(g E V), pulses u = IMDCT(V); an order-16 filter A
 *      fitted to (g E)^2; excitation e = A(z) d
 *   3. network: (e, u, d, noise) per ms + (E, g, bitrate) per frame -> a correction of e
 *   4. synthesis: 1 / A(z), de-emphasis
 *
 * The network can also run outside (WebGPU), between neural_prepare and neural_finish. */
#ifndef NEURAL_H
#define NEURAL_H

#include <stdint.h>

#include "codec.h"

/* Loads a model file (tools/export_neural.py) and keeps it for its rate. Returns the rate,
 * 0 if the file is not a model. Needed before codec_create(CODEC_NEURAL, rate, ...). */
int neural_load(const uint8_t *file, int size);

/* decode() in steps, for a network that runs elsewhere:
 *   frames = neural_parse(c, in, size)        size 0: lost packet, frames from the last one
 *   for i < frames:
 *     in = neural_prepare(c, i)               20 rows of 4 N/20 values, then N + 2 values
 *     out = the network's answer for `in`     20 rows of N/20 values, into neural_answer(c)
 *     neural_finish(c, pcm + i N) */
int neural_parse(Codec *c, const uint8_t *in, int size);
const float *neural_prepare(Codec *c, int i);
float *neural_answer(Codec *c);
void neural_network(Codec *c); /* the built-in network */
void neural_finish(Codec *c, float *pcm);

extern int neural_noise; /* 0: zeros instead of the noise input, for exact comparisons */

#endif
