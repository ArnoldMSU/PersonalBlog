/* mu-law PCM (G.711 style): every sample, 8 bits, uniform in the compressed domain
 * F(x) = sgn(x) ln(1 + mu|x|) / ln(1 + mu), mu = 255. As codecflow's MuLaw.
 * 10 ms frames; 128 kbps at 16 kHz, 64 kbps at 8 kHz. */
#include <math.h>
#include <stdlib.h>

#include "codec.h"

#define MU 255.0

static int mulaw_encode(Codec *c, const float *pcm, uint8_t *out) {
    for (int n = 0; n < c->frame; n++) {
        double v = pcm[n] < -1 ? -1 : (pcm[n] > 1 ? 1 : pcm[n]);
        double u = (v > 0 ? 1 : (v < 0 ? -1 : 0)) * log1p(MU * fabs(v)) / log1p(MU);
        double i = floor((u + 1) / (2.0 / 256));
        out[n] = (uint8_t)(i < 0 ? 0 : (i > 255 ? 255 : i));
    }
    return c->frame;
}

static void mulaw_decode(Codec *c, const uint8_t *in, int size, float *pcm) {
    for (int n = 0; n < c->frame; n++) {
        if (!in || n >= size) {
            pcm[n] = 0;
            continue;
        }
        double y = -1 + (in[n] + 0.5) * (2.0 / 256);
        pcm[n] = (float)((y > 0 ? 1 : -1) * expm1(fabs(y) * log1p(MU)) / MU);
    }
}

static void mulaw_destroy(Codec *c) { free(c); }

Codec *mulaw_create(int rate) {
    Codec *c = calloc(1, sizeof *c);
    c->kind = CODEC_MULAW, c->rate = rate, c->bps = 8 * rate;
    c->frame = rate / 100, c->max_bytes = c->frame, c->delay = 0;
    c->encode = mulaw_encode, c->decode = mulaw_decode, c->destroy = mulaw_destroy;
    return c;
}
