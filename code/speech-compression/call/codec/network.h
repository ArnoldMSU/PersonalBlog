/* The UNet of the neural codec, streaming: one call per 20 ms frame.
 *
 *   1 ms steps  (20, D0 = 128)  two conv blocks over (excitation, pulses, waveform, noise)
 *   5 ms steps  ( 4, D1 = 256)  attention over the last 400 ms
 *   20 ms step  ( 1, D2 = 512)  two attention blocks over the last 5 s
 *   and back up with skip connections -> the correction of the excitation
 *
 * The attention windows slide: keys and values of the past are kept, and a step only knows
 * how far back each one is (ALiBi). */
#ifndef NETWORK_H
#define NETWORK_H

#include <stdint.h>

typedef struct Network Network;             /* the weights */
typedef struct NetworkState NetworkState;   /* one stream's past */

/* Reads the weights at *at (moved past them); blk: samples per ms. NULL if cut short. */
Network *network_load(const uint8_t **at, const uint8_t *end, int blk);
void network_free(Network *n);
NetworkState *network_start(void);
void network_stop(NetworkState *s);

/* rows (20, 4 blk), cond (20 blk + 2) -> out (20, blk) */
void network_run(const Network *n, NetworkState *s, const float *rows, const float *cond, float *out);

#endif
