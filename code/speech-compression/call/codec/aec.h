// Echo cancellation and noise suppression in front of the encoder.
//
// Speakers leak into the microphone: the other side then hears itself, a few hundred
// milliseconds late. The canceller learns that path (an adaptive filter from what the
// speakers played to what the microphone picked up) and subtracts it. A second stage then
// removes what is left of the echo, steady background noise, and evens out the level.
// The codec only ever sees the cleaned signal:
//
//     microphone ─┬─► echo canceller ─► noise suppression + level ─► encoder
//     speakers ───┘   (adaptive filter)  (spectral gain per band)
//
// Both stages are speexdsp (MDF echo canceller, preprocessor), at 16 kHz in 10 ms frames.
#pragma once

typedef struct Cleaner Cleaner;

enum { CLEAN_ECHO = 1, CLEAN_NOISE = 2, CLEAN_LEVEL = 4 };

/** rate: 16000; tail_ms: the longest echo path to cancel; flags: CLEAN_*. */
Cleaner *cleaner_create(int rate, int tail_ms, int flags);
void cleaner_destroy(Cleaner *c);
int cleaner_frame(const Cleaner *c);

/** One frame: mic and ref (what the speakers played during the same frame) in [-1, 1];
 * writes the cleaned microphone to out (may alias mic). */
void cleaner_process(Cleaner *c, const float *mic, const float *ref, float *out);
