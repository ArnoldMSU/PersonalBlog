/* codec_create(): pick a family by kind. */
#include "codec.h"

#include <stddef.h>

Codec *codec_create(CodecKind kind, int rate, int bps) {
    switch (kind) {
#ifndef NEURAL_ONLY /* neural.wasm has only this one */
    case CODEC_MULAW: return mulaw_create(rate);
    case CODEC_WAX: return wax_create(rate, bps);
    case CODEC_PULSES: return pulses_create(rate, bps, 0);
    case CODEC_PULSES_V2: return pulses_create(rate, bps, 1);
    case CODEC_BINS: return bins_create(rate, bps);
#endif
#ifndef NO_NEURAL /* codecs.wasm leaves it out */
    case CODEC_NEURAL: return neural_create(rate, bps);
#endif
#ifdef WITH_OPUS
    case CODEC_OPUS: return opus_create(rate, bps);
#endif
    default: break;
    }
    return NULL;
}

void codec_destroy(Codec *c) {
    if (c) c->destroy(c);
}
