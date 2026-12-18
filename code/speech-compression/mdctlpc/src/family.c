/* codec_create() for the library: only the pulses coder (version 2). The call demo's
 * codec.c also links μ-law, WAX, the bins coder and Opus. */
#include <stddef.h>

#include "codec.h"

Codec *codec_create(CodecKind kind, int rate, int bps) {
    return kind == CODEC_PULSES_V2 ? pulses_create(rate, bps, 1) : NULL;
}

void codec_destroy(Codec *c) {
    if (c) c->destroy(c);
}
