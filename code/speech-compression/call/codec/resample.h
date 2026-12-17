/* Streaming sample-rate conversion (e.g. the browser's 48 kHz <-> the codec's 16 kHz):
 * a Kaiser-windowed sinc, 32 taps, interpolated between 256 phases. */
#ifndef RESAMPLE_H
#define RESAMPLE_H

typedef struct Resampler Resampler;

Resampler *resampler_create(int in_rate, int out_rate);
void resampler_destroy(Resampler *r);

/* Converts n input samples; returns how many were written to out (at most
 * n * out_rate / in_rate + 2). */
int resampler_run(Resampler *r, const float *in, int n, float *out);

#endif
