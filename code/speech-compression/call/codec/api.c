/* What the WebAssembly module exports to the page: plain functions on pointers into its
 * memory. The JavaScript side (web/codec-worker.js) allocates buffers with malloc and
 * reads and writes them through the module's memory. */
#include <stdlib.h>

#include "aec.h"
#include "codec.h"
#include "post.h"
#include "resample.h"

#define VC_EXPORT __attribute__((used, visibility("default")))

VC_EXPORT Codec *vc_create(int kind, int rate, int bps) { return codec_create(kind, rate, bps); }
VC_EXPORT void vc_destroy(Codec *c) { codec_destroy(c); }
VC_EXPORT int vc_frame(Codec *c) { return c->frame; }
VC_EXPORT int vc_max_bytes(Codec *c) { return c->max_bytes; }
VC_EXPORT int vc_delay(Codec *c) { return c->delay; }
VC_EXPORT int vc_encode(Codec *c, const float *pcm, uint8_t *out) { return c->encode(c, pcm, out); }
VC_EXPORT void vc_decode(Codec *c, const uint8_t *in, int size, float *pcm) {
    c->decode(c, size > 0 ? in : NULL, size, pcm);
}

VC_EXPORT Post *vc_post_create(int rate, int flags, int block) { return post_create(rate, flags, block); }
VC_EXPORT void vc_post_destroy(Post *p) { post_destroy(p); }
VC_EXPORT int vc_post_delay(Post *p) { return p->delay; }
VC_EXPORT void vc_post_process(Post *p, float *x, int n) { post_process(p, x, n); }

VC_EXPORT Resampler *vc_resampler_create(int in_rate, int out_rate) {
    return resampler_create(in_rate, out_rate);
}
VC_EXPORT void vc_resampler_destroy(Resampler *r) { resampler_destroy(r); }
VC_EXPORT int vc_resample(Resampler *r, const float *in, int n, float *out) {
    return resampler_run(r, in, n, out);
}

VC_EXPORT Cleaner *vc_cleaner_create(int rate, int tail_ms, int flags) {
    return cleaner_create(rate, tail_ms, flags);
}
VC_EXPORT void vc_cleaner_destroy(Cleaner *c) { cleaner_destroy(c); }
VC_EXPORT int vc_cleaner_frame(Cleaner *c) { return cleaner_frame(c); }
VC_EXPORT void vc_cleaner_process(Cleaner *c, const float *mic, const float *ref, float *out) {
    cleaner_process(c, mic, ref, out);
}

VC_EXPORT void *vc_malloc(int size) { return malloc(size); }
VC_EXPORT void vc_free(void *p) { free(p); }
