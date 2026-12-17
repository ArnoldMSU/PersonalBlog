/* Opus (libopus) behind the same interface, as the reference codec of the call.
 * 20 ms frames, VoIP mode, constant bitrate, so the kbps readout compares like with
 * like. A lost packet is concealed by libopus itself. */
#include <stdlib.h>

#include <opus.h>

#include "codec.h"

typedef struct {
    Codec base;
    OpusEncoder *enc;
    OpusDecoder *dec;
} Opus;

static int opus_encode_frame(Codec *c, const float *pcm, uint8_t *out) {
    Opus *s = (Opus *)c;
    int n = opus_encode_float(s->enc, pcm, c->frame, out, c->max_bytes);
    return n < 0 ? 0 : n;
}

static void opus_decode_frame(Codec *c, const uint8_t *in, int size, float *pcm) {
    Opus *s = (Opus *)c;
    int n = opus_decode_float(s->dec, in && size ? in : NULL, in ? size : 0, pcm, c->frame, 0);
    for (int i = n < 0 ? 0 : n; i < c->frame; i++) pcm[i] = 0;
}

static void opus_destroy(Codec *c) {
    Opus *s = (Opus *)c;
    opus_encoder_destroy(s->enc);
    opus_decoder_destroy(s->dec);
    free(s);
}

Codec *opus_create(int rate, int bps) {
    int err;
    Opus *s = calloc(1, sizeof *s);
    s->enc = opus_encoder_create(rate, 1, OPUS_APPLICATION_VOIP, &err);
    s->dec = opus_decoder_create(rate, 1, &err);
    opus_encoder_ctl(s->enc, OPUS_SET_BITRATE(bps));
    opus_encoder_ctl(s->enc, OPUS_SET_VBR(0));
    opus_encoder_ctl(s->enc, OPUS_SET_COMPLEXITY(9));
    Codec *c = &s->base;
    c->kind = CODEC_OPUS, c->rate = rate, c->bps = bps;
    opus_int32 lookahead = 0;
    opus_encoder_ctl(s->enc, OPUS_GET_LOOKAHEAD(&lookahead));
    c->frame = rate / 50, c->max_bytes = 1275, c->delay = lookahead;
    c->encode = opus_encode_frame, c->decode = opus_decode_frame, c->destroy = opus_destroy;
    return c;
}
