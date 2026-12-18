/* The library behind include/mdctlpc.h: a thin layer over the call demo's C codec
 * (../call/codec: pulses.c, version 2, and post.c), which matches the PyTorch reference
 * of the write-up to float32 rounding. This file adds the frame API, the .mlpc
 * container, and the bit-exact packing of frames back to back.
 */
#include "mdctlpc.h"

#include <stdlib.h>
#include <string.h>

#include "codec.h"
#include "post.h"

#ifndef MDCTLPC_NO_THREADS
#include <pthread.h>
#endif

#define CODEC_ID 1 /* MDCT-LPC companded pulses (call/codec kind CODEC_PULSES_V2) */
static const uint8_t MAGIC[4] = {'M', 'L', 'P', 'C'};

const char *mdctlpc_error_text(int error) {
    switch (error) {
    case MDCTLPC_OK: return "ok";
    case MDCTLPC_BAD_RATE: return "sample rate must be 16000 or 24000";
    case MDCTLPC_BAD_BITRATE: return "bitrate must be 6000 to 32000 bits per second";
    case MDCTLPC_BAD_HEADER: return "not an .mlpc file, or its header is damaged";
    case MDCTLPC_BAD_VERSION: return "an .mlpc file of a newer format";
    case MDCTLPC_NO_MEMORY: return "out of memory";
    default: return "unknown error";
    }
}

static int set_error(int *error, int value) {
    if (error) *error = value;
    return value;
}

int mdctlpc_frame_samples(int rate) { return rate == 16000 || rate == 24000 ? rate / 50 : 0; }

static int check(int rate, int bps) {
    if (!mdctlpc_frame_samples(rate)) return MDCTLPC_BAD_RATE;
    if (bps < MDCTLPC_MIN_BPS || bps > MDCTLPC_MAX_BPS) return MDCTLPC_BAD_BITRATE;
    return MDCTLPC_OK;
}

static Codec *make_codec(int rate, int bps, int *error) {
    int status = check(rate, bps);
    if (status) {
        set_error(error, status);
        return NULL;
    }
    Codec *c = codec_create(CODEC_PULSES_V2, rate, bps);
    set_error(error, c ? MDCTLPC_OK : MDCTLPC_NO_MEMORY);
    return c;
}

int mdctlpc_frame_bits(int rate, int bps) {
    int error;
    Codec *c = make_codec(rate, bps, &error);
    if (!c) return error;
    int bits = c->frame_bits;
    codec_destroy(c);
    return bits;
}

/* Our flags -> post.c's; pulses v2 scores best with the plain AMR-style chain. */
static Post *make_post(int rate, int flags, int block) {
    int f = (flags & MDCTLPC_POST_FILTER ? POST_FILTER : 0) | (flags & MDCTLPC_MASTER ? POST_MASTER : 0);
    return f ? post_create(rate, f | POST_PLAIN, block) : NULL;
}

/* -------------------------------------------------------------------------------------
 * Frames
 * ------------------------------------------------------------------------------------- */
struct mdctlpc_encoder {
    Codec *codec;
};

struct mdctlpc_decoder {
    Codec *codec;
    Post *post;
};

mdctlpc_encoder *mdctlpc_encoder_create(int rate, int bps, int *error) {
    Codec *c = make_codec(rate, bps, error);
    if (!c) return NULL;
    mdctlpc_encoder *e = calloc(1, sizeof *e);
    if (!e) {
        codec_destroy(c);
        set_error(error, MDCTLPC_NO_MEMORY);
        return NULL;
    }
    e->codec = c;
    return e;
}

void mdctlpc_encoder_destroy(mdctlpc_encoder *e) {
    if (!e) return;
    codec_destroy(e->codec);
    free(e);
}

int mdctlpc_encode(mdctlpc_encoder *e, const float *pcm, uint8_t *packet) {
    return e->codec->encode(e->codec, pcm, packet);
}

mdctlpc_decoder *mdctlpc_decoder_create(int rate, int bps, int flags, int *error) {
    Codec *c = make_codec(rate, bps, error);
    if (!c) return NULL;
    mdctlpc_decoder *d = calloc(1, sizeof *d);
    if (!d) {
        codec_destroy(c);
        set_error(error, MDCTLPC_NO_MEMORY);
        return NULL;
    }
    d->codec = c;
    d->post = make_post(rate, flags, c->frame);
    return d;
}

void mdctlpc_decoder_destroy(mdctlpc_decoder *d) {
    if (!d) return;
    codec_destroy(d->codec);
    if (d->post) post_destroy(d->post);
    free(d);
}

void mdctlpc_decode(mdctlpc_decoder *d, const uint8_t *packet, int size, float *pcm) {
    d->codec->decode(d->codec, size > 0 ? packet : NULL, size, pcm);
    if (d->post) post_process(d->post, pcm, d->codec->frame);
}

int mdctlpc_decoder_delay(const mdctlpc_decoder *d) {
    return d->codec->delay + (d->post ? d->post->delay : 0);
}

/* -------------------------------------------------------------------------------------
 * Header
 * ------------------------------------------------------------------------------------- */
static uint32_t crc32(const uint8_t *p, size_t n) { /* IEEE 802.3, as zlib */
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < n; i++) {
        c ^= p[i];
        for (int k = 0; k < 8; k++) c = c & 1 ? (c >> 1) ^ 0xedb88320u : c >> 1;
    }
    return ~c;
}

static void put_le(uint8_t *p, uint64_t v, int bytes) {
    for (int i = 0; i < bytes; i++) p[i] = (uint8_t)(v >> (8 * i));
}

static uint64_t get_le(const uint8_t *p, int bytes) {
    uint64_t v = 0;
    for (int i = 0; i < bytes; i++) v |= (uint64_t)p[i] << (8 * i);
    return v;
}

void mdctlpc_header_write(const mdctlpc_header *h, uint8_t *b) {
    memcpy(b, MAGIC, 4);
    b[4] = (uint8_t)h->format_version;
    b[5] = (uint8_t)h->codec;
    put_le(b + 6, (uint64_t)h->frame_bits, 2);
    put_le(b + 8, (uint64_t)h->rate, 4);
    put_le(b + 12, (uint64_t)h->bps, 4);
    put_le(b + 16, h->samples, 8);
    put_le(b + 24, (uint64_t)h->source_rate, 4);
    put_le(b + 28, crc32(b, 28), 4);
}

int mdctlpc_header_parse(const uint8_t *b, mdctlpc_header *h) {
    if (memcmp(b, MAGIC, 4) || get_le(b + 28, 4) != crc32(b, 28)) return MDCTLPC_BAD_HEADER;
    h->format_version = b[4];
    h->codec = b[5];
    h->frame_bits = (int)get_le(b + 6, 2);
    h->rate = (int)get_le(b + 8, 4);
    h->bps = (int)get_le(b + 12, 4);
    h->samples = get_le(b + 16, 8);
    h->source_rate = (int)get_le(b + 24, 4);
    if (h->format_version > MDCTLPC_FORMAT_VERSION || h->codec != CODEC_ID) return MDCTLPC_BAD_VERSION;
    return check(h->rate, h->bps);
}

/* -------------------------------------------------------------------------------------
 * Writer
 * ------------------------------------------------------------------------------------- */
struct mdctlpc_writer {
    mdctlpc_header h;
    int N, packet_bytes;
    int threads;             /* encoders; > 1 codes a block of frames in parallel */
    Codec **coders;
    float *block;            /* frames waiting to be coded, block_cap of them */
    int block_cap, block_frames, fill; /* fill: samples in the frame being gathered */
    float *last;             /* the frame before the block (zeros at the start) */
    uint8_t *packets;        /* the block's packets */
    uint64_t frames;         /* frames written */
    uint8_t acc;             /* the partial output byte */
    int acc_bits;            /* its bits in use, 0..7 */
    int started, finished;
};

static void free_coders(mdctlpc_writer *w) {
    for (int i = 0; i < w->threads; i++) codec_destroy(w->coders[i]);
    free(w->coders), free(w->block), free(w->last), free(w->packets);
    w->coders = NULL, w->block = w->last = NULL, w->packets = NULL;
}

/* threads coders and a block of 32 frames per coder (one frame when there is one). */
static int alloc_coders(mdctlpc_writer *w, int threads) {
    w->threads = threads;
    w->block_cap = threads > 1 ? 32 * threads : 1;
    w->coders = calloc((size_t)threads, sizeof(Codec *));
    w->block = calloc((size_t)w->block_cap * w->N, sizeof(float));
    w->last = calloc((size_t)w->N, sizeof(float));
    w->packets = calloc((size_t)w->block_cap * w->packet_bytes, 1);
    int ok = w->coders && w->block && w->last && w->packets;
    for (int i = 0; ok && i < threads; i++) ok = (w->coders[i] = make_codec(w->h.rate, w->h.bps, NULL)) != NULL;
    if (!ok) free_coders(w);
    return ok;
}

mdctlpc_writer *mdctlpc_writer_create(int rate, int bps, int *error) {
    Codec *c = make_codec(rate, bps, error);
    if (!c) return NULL;
    mdctlpc_writer *w = calloc(1, sizeof *w);
    if (w) {
        w->h = (mdctlpc_header){MDCTLPC_FORMAT_VERSION, CODEC_ID, c->frame_bits, rate, bps, 0, 0};
        w->N = c->frame, w->packet_bytes = c->max_bytes;
    }
    codec_destroy(c);
    if (!w || !alloc_coders(w, 1)) {
        free(w);
        set_error(error, MDCTLPC_NO_MEMORY);
        return NULL;
    }
    return w;
}

void mdctlpc_writer_destroy(mdctlpc_writer *w) {
    if (!w) return;
    free_coders(w);
    free(w);
}

int mdctlpc_writer_set_threads(mdctlpc_writer *w, int threads) {
#ifdef MDCTLPC_NO_THREADS
    threads = 1;
#endif
    if (threads < 1) threads = 1;
    if (threads > 64) threads = 64;
    if (w->started || threads == w->threads) return w->threads;
    free_coders(w);
    if (!alloc_coders(w, threads) && !alloc_coders(w, 1)) return 0;
    return w->threads;
}

void mdctlpc_writer_set_source_rate(mdctlpc_writer *w, int source_rate) {
    w->h.source_rate = source_rate == w->h.rate ? 0 : source_rate;
}

size_t mdctlpc_writer_bound(const mdctlpc_writer *w, size_t n) {
    /* any state: up to a full block is held back, plus the frames n completes */
    return MDCTLPC_HEADER_BYTES + (n / (size_t)w->N + (size_t)w->block_cap + 2) * (size_t)w->packet_bytes + 1;
}

void mdctlpc_writer_header(const mdctlpc_writer *w, uint8_t *bytes) { mdctlpc_header_write(&w->h, bytes); }

/* One coder's share of a block. The encoder's only memory is the previous frame's
 * samples (the MDCT window spans two frames), so coding the frame before the share
 * first makes the packets bit-identical to coding everything in one sequence. */
typedef struct {
    Codec *c;
    const float *prev, *frames;
    int count, N, stride;
    uint8_t *packets;
} Share;

static void *code_share(void *arg) {
    Share *s = arg;
    uint8_t scratch[MDCTLPC_MAX_PACKET_BYTES];
    if (s->prev) s->c->encode(s->c, s->prev, scratch);
    for (int i = 0; i < s->count; i++)
        s->c->encode(s->c, s->frames + (size_t)i * s->N, s->packets + (size_t)i * s->stride);
    return NULL;
}

/* Codes the block and appends each packet's frame_bits bits, most significant first. */
static size_t flush_block(mdctlpc_writer *w, uint8_t *out) {
    int F = w->block_frames, N = w->N;
    if (!F) return 0;
    if (w->threads == 1) {
        Share s = {w->coders[0], NULL, w->block, F, N, w->packet_bytes, w->packets};
        code_share(&s);
    } else {
        Share shares[64];
        int per = (F + w->threads - 1) / w->threads, used = 0;
        for (int t = 0; t < w->threads && t * per < F; t++, used++) {
            int first = t * per, count = F - first < per ? F - first : per;
            shares[t] = (Share){w->coders[t], first ? w->block + (size_t)(first - 1) * N : w->last,
                                w->block + (size_t)first * N, count, N, w->packet_bytes,
                                w->packets + (size_t)first * w->packet_bytes};
        }
#ifndef MDCTLPC_NO_THREADS
        pthread_t ids[64];
        int started[64] = {0};
        for (int t = 1; t < used; t++) started[t] = !pthread_create(&ids[t], NULL, code_share, &shares[t]);
        code_share(&shares[0]);
        for (int t = 1; t < used; t++) {
            if (started[t]) pthread_join(ids[t], NULL);
            else code_share(&shares[t]);
        }
#else
        for (int t = 0; t < used; t++) code_share(&shares[t]);
#endif
        memcpy(w->last, w->block + (size_t)(F - 1) * N, sizeof(float) * N);
    }
    size_t n = 0;
    for (int f = 0; f < F; f++) {
        const uint8_t *packet = w->packets + (size_t)f * w->packet_bytes;
        for (int i = 0; i < w->h.frame_bits; i++) {
            int bit = packet[i >> 3] >> (7 - (i & 7)) & 1;
            w->acc = (uint8_t)(w->acc | bit << (7 - w->acc_bits));
            if (++w->acc_bits == 8) out[n++] = w->acc, w->acc = 0, w->acc_bits = 0;
        }
    }
    w->frames += (uint64_t)F;
    w->block_frames = 0;
    return n;
}

static size_t start(mdctlpc_writer *w, uint8_t *out) {
    if (w->started) return 0;
    w->started = 1;
    mdctlpc_header_write(&w->h, out);
    return MDCTLPC_HEADER_BYTES;
}

/* Adds n samples to the block, coding it whenever it is full. */
static size_t push(mdctlpc_writer *w, const float *pcm, size_t n, uint8_t *out) {
    size_t written = 0;
    while (n > 0) {
        float *frame = w->block + (size_t)w->block_frames * w->N;
        size_t take = (size_t)(w->N - w->fill) < n ? (size_t)(w->N - w->fill) : n;
        if (pcm) memcpy(frame + w->fill, pcm, take * sizeof(float)), pcm += take;
        else memset(frame + w->fill, 0, take * sizeof(float));
        w->fill += (int)take, n -= take;
        if (w->fill == w->N) {
            w->fill = 0;
            if (++w->block_frames == w->block_cap) written += flush_block(w, out + written);
        }
    }
    return written;
}

size_t mdctlpc_writer_write(mdctlpc_writer *w, const float *pcm, size_t n, uint8_t *out) {
    if (w->finished) return 0;
    size_t written = start(w, out);
    w->h.samples += n;
    return written + push(w, pcm, n, out + written);
}

size_t mdctlpc_writer_finish(mdctlpc_writer *w, uint8_t *out) {
    if (w->finished) return 0;
    size_t written = start(w, out);
    /* the decoder is one frame behind: code until the frames cover samples + N */
    uint64_t N = (uint64_t)w->N, need = (w->h.samples + N + N - 1) / N;
    uint64_t have = w->frames + (uint64_t)w->block_frames;
    written += push(w, NULL, (size_t)((need - have) * N - (uint64_t)w->fill), out + written);
    written += flush_block(w, out + written);
    if (w->acc_bits) out[written++] = w->acc, w->acc = 0, w->acc_bits = 0;
    w->finished = 1;
    return written;
}

/* -------------------------------------------------------------------------------------
 * Reader
 * ------------------------------------------------------------------------------------- */
struct mdctlpc_reader {
    mdctlpc_header h;
    mdctlpc_decoder *dec;
    uint8_t packet[MDCTLPC_MAX_PACKET_BYTES];
    int bits;          /* bits gathered into packet */
    uint64_t skip;     /* decoded samples still to drop (the delay) */
    uint64_t emitted;  /* samples returned */
    int finished;
};

mdctlpc_reader *mdctlpc_reader_create(const uint8_t *header, int flags, int *error) {
    mdctlpc_header h;
    int status = mdctlpc_header_parse(header, &h);
    if (status) {
        set_error(error, status);
        return NULL;
    }
    mdctlpc_decoder *dec = mdctlpc_decoder_create(h.rate, h.bps, flags, error);
    if (!dec) return NULL;
    if (dec->codec->frame_bits != h.frame_bits) { /* written by another build of the coder */
        mdctlpc_decoder_destroy(dec);
        set_error(error, MDCTLPC_BAD_VERSION);
        return NULL;
    }
    mdctlpc_reader *r = calloc(1, sizeof *r);
    if (!r) {
        mdctlpc_decoder_destroy(dec);
        set_error(error, MDCTLPC_NO_MEMORY);
        return NULL;
    }
    r->h = h;
    r->dec = dec;
    r->skip = (uint64_t)mdctlpc_decoder_delay(dec);
    return r;
}

void mdctlpc_reader_destroy(mdctlpc_reader *r) {
    if (!r) return;
    mdctlpc_decoder_destroy(r->dec);
    free(r);
}

const mdctlpc_header *mdctlpc_reader_info(const mdctlpc_reader *r) { return &r->h; }

size_t mdctlpc_reader_bound(const mdctlpc_reader *r, size_t size) {
    size_t N = (size_t)r->dec->codec->frame;
    size_t post = r->dec->post ? (size_t)r->dec->post->delay : 0;
    return (size * 8 / (size_t)r->h.frame_bits + 2) * N + post + N;
}

/* Hands n decoded samples on: drops the delay, stops at the original's length. */
static size_t deliver(mdctlpc_reader *r, const float *x, size_t n, float *out) {
    if (r->skip) {
        size_t s = r->skip < n ? (size_t)r->skip : n;
        r->skip -= s, x += s, n -= s;
    }
    if (r->h.samples && r->emitted + n > r->h.samples) n = (size_t)(r->h.samples - r->emitted);
    memcpy(out, x, n * sizeof(float));
    r->emitted += n;
    return n;
}

size_t mdctlpc_reader_read(mdctlpc_reader *r, const uint8_t *data, size_t size, float *pcm) {
    if (r->finished) return 0;
    int N = r->dec->codec->frame, bytes = (r->h.frame_bits + 7) / 8;
    float frame[MDCTLPC_MAX_FRAME_SAMPLES];
    size_t out = 0;
    for (size_t i = 0; i < size; i++) {
        for (int b = 7; b >= 0; b--) {
            if (r->bits == 0) memset(r->packet, 0, (size_t)bytes);
            r->packet[r->bits >> 3] |= (uint8_t)((data[i] >> b & 1) << (7 - (r->bits & 7)));
            if (++r->bits == r->h.frame_bits) {
                mdctlpc_decode(r->dec, r->packet, bytes, frame);
                out += deliver(r, frame, (size_t)N, pcm + out);
                r->bits = 0;
            }
        }
    }
    return out;
}

size_t mdctlpc_reader_finish(mdctlpc_reader *r, float *pcm) {
    if (r->finished) return 0;
    r->finished = 1;
    if (!r->dec->post) return 0;
    /* push silence through post-processing to bring out what its look-ahead holds */
    int N = r->dec->codec->frame;
    float frame[MDCTLPC_MAX_FRAME_SAMPLES];
    size_t out = 0;
    for (int left = r->dec->post->delay; left > 0; left -= N) {
        memset(frame, 0, sizeof frame);
        post_process(r->dec->post, frame, N);
        out += deliver(r, frame, (size_t)(left < N ? left : N), pcm + out);
    }
    return out;
}
