/* WAV files read and written in pieces, so a recording of any length takes constant
 * memory. Reads 8/16/24/32-bit integer and 32/64-bit float PCM (also the "extensible"
 * header) and mixes all channels to mono; writes mono 16-bit or float PCM. */
#ifndef WAV_H
#define WAV_H

#include <stdint.h>
#include <stdio.h>

typedef struct {
    FILE *f;
    int rate, channels, bits, is_float;
    uint64_t frames, left; /* samples per channel: all, still to read */
    uint8_t *raw;
    size_t raw_cap;
} WavIn;

/* 0 on success, else prints why and returns -1. path "-" reads standard input. */
int wav_open(WavIn *w, const char *path);
/* Up to n mono samples into out; returns how many (0 at the end). */
size_t wav_read(WavIn *w, float *out, size_t n);
void wav_close(WavIn *w);

typedef struct {
    FILE *f;
    int rate, is_float;
    uint64_t frames;
} WavOut;

/* path "-" writes standard output (its header then says "length unknown"). */
int wav_create(WavOut *w, const char *path, int rate, int is_float);
int wav_write(WavOut *w, const float *x, size_t n);
/* Fills in the lengths when the file can seek. */
int wav_finish(WavOut *w);

#endif
