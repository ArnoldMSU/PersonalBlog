/* What the WebAssembly module exports to the page: plain functions on pointers into its
 * memory. The JavaScript side (web/codec-worker.js) allocates buffers with malloc and
 * reads and writes them through the module's memory. */
#include <stdlib.h>

#include "codec.h"
#include "post.h"
#include "resample.h"

#define EXPORT __attribute__((used, visibility("default")))

EXPORT Codec *vc_create(int kind, int rate, int bps) { return codec_create(kind, rate, bps); }
EXPORT void vc_destroy(Codec *c) { codec_destroy(c); }
EXPORT int vc_frame(Codec *c) { return c->frame; }
EXPORT int vc_max_bytes(Codec *c) { return c->max_bytes; }
EXPORT int vc_delay(Codec *c) { return c->delay; }
EXPORT int vc_encode(Codec *c, const float *pcm, uint8_t *out) { return c->encode(c, pcm, out); }
EXPORT void vc_decode(Codec *c, const uint8_t *in, int size, float *pcm) {
    c->decode(c, size > 0 ? in : NULL, size, pcm);
}

EXPORT Post *vc_post_create(int rate, int flags, int block) { return post_create(rate, flags, block); }
EXPORT void vc_post_destroy(Post *p) { post_destroy(p); }
EXPORT int vc_post_delay(Post *p) { return p->delay; }
EXPORT void vc_post_process(Post *p, float *x, int n) { post_process(p, x, n); }

EXPORT Resampler *vc_resampler_create(int in_rate, int out_rate) {
    return resampler_create(in_rate, out_rate);
}
EXPORT void vc_resampler_destroy(Resampler *r) { resampler_destroy(r); }
EXPORT int vc_resample(Resampler *r, const float *in, int n, float *out) {
    return resampler_run(r, in, n, out);
}

EXPORT void *vc_malloc(int size) { return malloc(size); }
EXPORT void vc_free(void *p) { free(p); }
