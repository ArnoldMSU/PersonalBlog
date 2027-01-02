/* What neural.wasm exports: the neural codec alone, in a module of its own that the page
 * only fetches when someone picks it (it needs WebAssembly SIMD, codecs.wasm does not). */
#include <stdlib.h>

#include "neural.h"

#define NC_EXPORT __attribute__((used, visibility("default")))

NC_EXPORT void *nc_malloc(int size) { return malloc(size); }
NC_EXPORT void nc_free(void *p) { free(p); }
NC_EXPORT int nc_load(const uint8_t *file, int size) { return neural_load(file, size); }
NC_EXPORT Codec *nc_create(int rate, int bps) { return codec_create(CODEC_NEURAL, rate, bps); }
NC_EXPORT void nc_destroy(Codec *c) { codec_destroy(c); }
NC_EXPORT int nc_frame(Codec *c) { return c->frame; }
NC_EXPORT int nc_delay(Codec *c) { return c->delay; }
NC_EXPORT int nc_encode(Codec *c, const float *pcm, uint8_t *out) { return c->encode(c, pcm, out); }
NC_EXPORT void nc_decode(Codec *c, const uint8_t *in, int size, float *pcm) {
    c->decode(c, size > 0 ? in : NULL, size, pcm);
}
/* the decoder in steps, for the network on the GPU (neural.h) */
NC_EXPORT int nc_parse(Codec *c, const uint8_t *in, int size) { return neural_parse(c, in, size); }
NC_EXPORT const float *nc_prepare(Codec *c, int i) { return neural_prepare(c, i); }
NC_EXPORT void nc_network(Codec *c) { neural_network(c); }
NC_EXPORT float *nc_answer(Codec *c) { return neural_answer(c); }
NC_EXPORT void nc_finish(Codec *c, float *pcm) { neural_finish(c, pcm); }
NC_EXPORT void nc_noise(int on) { neural_noise = on; }
