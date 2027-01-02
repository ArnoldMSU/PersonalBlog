/* The codecs of the call demo behind one small interface.
 *
 * A codec works on frames of `frame` samples at `rate` Hz: the encoder turns one frame of
 * speech into at most `max_bytes` bytes, the decoder turns those bytes back into one
 * frame. Decoding NULL means the packet was lost: the decoder fills the frame in (here
 * simply by fading out what it had). The decoded speech is `delay` samples behind.
 *
 *     Codec *c = codec_create(CODEC_PULSES, 16000, 12000);
 *     int n = c->encode(c, pcm, bytes);
 *     c->decode(c, bytes, n, out);
 */
#ifndef CODEC_H
#define CODEC_H

#include <stdint.h>

typedef enum {
    CODEC_MULAW = 1,  /* G.711-style mu-law PCM, 8 bits per sample */
    CODEC_WAX = 2,    /* wavelet bands + adaptive bits per band */
    CODEC_PULSES = 3, /* MDCT-domain LPC with the flat spectrum sent as sparse pulses */
    CODEC_OPUS = 4,   /* libopus, the reference (built with -DWITH_OPUS) */
    CODEC_BINS = 5,   /* MDCT-domain LPC with the flat spectrum sent bin by bin, ear-shaped */
    CODEC_PULSES_V2 = 6, /* pulses, version 2: companded, folded positions, Bark weight */
    CODEC_NEURAL = 8,    /* the same pulses at 2-8 kbps, decoded by a neural network (neural.h) */
} CodecKind;

typedef struct Codec Codec;

struct Codec {
    CodecKind kind;
    int rate, bps;               /* sample rate and nominal bitrate */
    int frame, max_bytes, delay; /* samples per frame, bytes per frame, delay */
    int frame_bits;              /* exact bits of every frame when fixed (pulses), else 0 */
    int (*encode)(Codec *c, const float *pcm, uint8_t *out);
    void (*decode)(Codec *c, const uint8_t *in, int size, float *pcm);
    void (*destroy)(Codec *c);
};

Codec *codec_create(CodecKind kind, int rate, int bps);
void codec_destroy(Codec *c);

/* One constructor per file. */
Codec *mulaw_create(int rate);
Codec *wax_create(int rate, int bps);
Codec *pulses_create(int rate, int bps, int v2);
Codec *opus_create(int rate, int bps);
Codec *bins_create(int rate, int bps);
Codec *neural_create(int rate, int bps);

#endif
