/* What web/mdctlpc.wasm exports: the library's functions (include/mdctlpc.h) under
 * the same names, plus malloc and free for the buffers that web/mdctlpc.js passes in
 * the module's memory. Built by `make wasm` with -DMDCTLPC_NO_THREADS. */
#include <stdlib.h>

#include "mdctlpc.h"

#define EXPORT __attribute__((used, visibility("default")))

EXPORT void *ml_malloc(int size) { return malloc((size_t)size); }
EXPORT void ml_free(void *p) { free(p); }

EXPORT int ml_frame_samples(int rate) { return mdctlpc_frame_samples(rate); }
EXPORT int ml_frame_bits(int rate, int bps) { return mdctlpc_frame_bits(rate, bps); }

EXPORT mdctlpc_encoder *ml_encoder_create(int rate, int bps) { return mdctlpc_encoder_create(rate, bps, NULL); }
EXPORT void ml_encoder_destroy(mdctlpc_encoder *e) { mdctlpc_encoder_destroy(e); }
EXPORT int ml_encode(mdctlpc_encoder *e, const float *pcm, uint8_t *packet) { return mdctlpc_encode(e, pcm, packet); }

EXPORT mdctlpc_decoder *ml_decoder_create(int rate, int bps, int flags) {
    return mdctlpc_decoder_create(rate, bps, flags, NULL);
}
EXPORT void ml_decoder_destroy(mdctlpc_decoder *d) { mdctlpc_decoder_destroy(d); }
EXPORT void ml_decode(mdctlpc_decoder *d, const uint8_t *packet, int size, float *pcm) {
    mdctlpc_decode(d, packet, size, pcm);
}
EXPORT int ml_decoder_delay(const mdctlpc_decoder *d) { return mdctlpc_decoder_delay(d); }

EXPORT mdctlpc_writer *ml_writer_create(int rate, int bps, int source_rate) {
    mdctlpc_writer *w = mdctlpc_writer_create(rate, bps, NULL);
    if (w) mdctlpc_writer_set_source_rate(w, source_rate);
    return w;
}
EXPORT void ml_writer_destroy(mdctlpc_writer *w) { mdctlpc_writer_destroy(w); }
EXPORT int ml_writer_bound(const mdctlpc_writer *w, int n) { return (int)mdctlpc_writer_bound(w, (size_t)n); }
EXPORT int ml_writer_write(mdctlpc_writer *w, const float *pcm, int n, uint8_t *out) {
    return (int)mdctlpc_writer_write(w, pcm, (size_t)n, out);
}
EXPORT int ml_writer_finish(mdctlpc_writer *w, uint8_t *out) { return (int)mdctlpc_writer_finish(w, out); }
EXPORT void ml_writer_header(const mdctlpc_writer *w, uint8_t *out) { mdctlpc_writer_header(w, out); }

/* Reader: returns the reader, or a negative mdctlpc_error. */
EXPORT intptr_t ml_reader_create(const uint8_t *header, int flags) {
    int error = 0;
    mdctlpc_reader *r = mdctlpc_reader_create(header, flags, &error);
    return r ? (intptr_t)r : error;
}
EXPORT void ml_reader_destroy(mdctlpc_reader *r) { mdctlpc_reader_destroy(r); }
EXPORT int ml_reader_bound(const mdctlpc_reader *r, int size) { return (int)mdctlpc_reader_bound(r, (size_t)size); }
EXPORT int ml_reader_read(mdctlpc_reader *r, const uint8_t *data, int size, float *pcm) {
    return (int)mdctlpc_reader_read(r, data, (size_t)size, pcm);
}
EXPORT int ml_reader_finish(mdctlpc_reader *r, float *pcm) { return (int)mdctlpc_reader_finish(r, pcm); }

/* The header's fields, for the page: rate, bps, frame_bits, source_rate, samples (low,
 * high 32 bits). */
EXPORT int ml_reader_field(const mdctlpc_reader *r, int i) {
    const mdctlpc_header *h = mdctlpc_reader_info(r);
    switch (i) {
    case 0: return h->rate;
    case 1: return h->bps;
    case 2: return h->frame_bits;
    case 3: return h->source_rate;
    case 4: return (int)(uint32_t)h->samples;
    case 5: return (int)(uint32_t)(h->samples >> 32);
    default: return 0;
    }
}
