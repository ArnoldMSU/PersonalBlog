/* Tests of the library: the frame API, the .mlpc container in odd-sized pieces, the
 * threaded writer, lost frames and damaged headers. Runs on a clip of the write-up
 * (../data/clips/en-female.wav, 16 kHz), resampled to 24 kHz for the 24 kHz cases.
 *
 *     make test
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mdctlpc.h"
#include "resample.h"
#include "wav.h"

static int failures = 0;
#define CHECK(cond, ...)                                                                    \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            failures++;                                                                     \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);                            \
            fprintf(stderr, __VA_ARGS__);                                                   \
            fprintf(stderr, "\n");                                                          \
        }                                                                                   \
    } while (0)

typedef struct {
    float *x;
    size_t n;
} Signal;

static Signal load(const char *path, int rate) {
    WavIn w;
    Signal s = {0};
    if (wav_open(&w, path)) exit(1);
    s.x = malloc(sizeof(float) * (size_t)w.frames);
    s.n = wav_read(&w, s.x, (size_t)w.frames);
    if (rate != w.rate) {
        Resampler *r = resampler_create(w.rate, rate);
        float *y = malloc(sizeof(float) * (s.n * rate / w.rate + 4));
        s.n = (size_t)resampler_run(r, s.x, (int)s.n, y);
        resampler_destroy(r);
        free(s.x);
        s.x = y;
    }
    wav_close(&w);
    return s;
}

/* Writes x in pieces of the given sizes (cycled) on `threads` threads. */
static uint8_t *write_file(const Signal *s, int rate, int bps, int threads, const size_t *pieces, size_t *size) {
    mdctlpc_writer *w = mdctlpc_writer_create(rate, bps, NULL);
    mdctlpc_writer_set_threads(w, threads);
    uint8_t *out = malloc(mdctlpc_writer_bound(w, s->n) + 64);
    size_t n = 0, at = 0;
    for (int i = 0; at < s->n; i++) {
        size_t take = pieces[i % 4] < s->n - at ? pieces[i % 4] : s->n - at;
        n += mdctlpc_writer_write(w, s->x + at, take, out + n);
        at += take;
    }
    n += mdctlpc_writer_finish(w, out + n);
    mdctlpc_writer_header(w, out); /* the final length */
    mdctlpc_writer_destroy(w);
    *size = n;
    return out;
}

static float *read_file(const uint8_t *file, size_t size, int flags, const size_t *pieces, size_t *n) {
    int error;
    mdctlpc_reader *r = mdctlpc_reader_create(file, flags, &error);
    CHECK(r, "reader: %s", mdctlpc_error_text(error));
    if (!r) exit(1);
    float *y = malloc(sizeof(float) * mdctlpc_reader_bound(r, size));
    size_t got = 0, at = MDCTLPC_HEADER_BYTES;
    for (int i = 0; at < size; i++) {
        size_t take = pieces[i % 4] < size - at ? pieces[i % 4] : size - at;
        got += mdctlpc_reader_read(r, file + at, take, y + got);
        at += take;
    }
    got += mdctlpc_reader_finish(r, y + got);
    mdctlpc_reader_destroy(r);
    *n = got;
    return y;
}

/* SNR of y against x in dB (the codec is perceptual, so this is only a sanity check). */
static double snr(const float *x, const float *y, size_t n) {
    double s = 0, e = 0;
    for (size_t i = 0; i < n; i++) s += (double)x[i] * x[i], e += (double)(x[i] - y[i]) * (x[i] - y[i]);
    return 10 * log10(s / (e + 1e-20));
}

static void test_rate(const Signal *s, int rate, int bps) {
    int N = mdctlpc_frame_samples(rate), bits = mdctlpc_frame_bits(rate, bps);
    CHECK(bits > 0 && bits <= bps / 50, "%d Hz %d bps: %d bits per frame", rate, bps, bits);

    /* frame API: decoded = input delayed by one frame (no post-processing) */
    mdctlpc_encoder *e = mdctlpc_encoder_create(rate, bps, NULL);
    mdctlpc_decoder *d = mdctlpc_decoder_create(rate, bps, 0, NULL);
    CHECK(mdctlpc_decoder_delay(d) == N, "delay %d", mdctlpc_decoder_delay(d));
    size_t frames = (s->n + N - 1) / N + 1;
    float *x = calloc(frames * N, sizeof(float)), *direct = calloc(frames * N, sizeof(float));
    memcpy(x, s->x, s->n * sizeof(float));
    uint8_t packet[MDCTLPC_MAX_PACKET_BYTES];
    for (size_t f = 0; f < frames; f++) {
        int size = mdctlpc_encode(e, x + f * N, packet);
        CHECK(size == (bits + 7) / 8, "packet of %d bytes, expected %d", size, (bits + 7) / 8);
        mdctlpc_decode(d, packet, size, direct + f * N);
    }
    double q = snr(s->x, direct + N, s->n);
    CHECK(q > 3, "%d Hz %d bps: SNR %.1f dB", rate, bps, q);

    /* the container, in odd pieces, gives the frame API's samples exactly */
    const size_t in_pieces[4] = {1, 333, 4096, 77}, byte_pieces[4] = {5, 1, 1000, 3};
    const size_t whole[4] = {(size_t)-1, (size_t)-1, (size_t)-1, (size_t)-1};
    size_t size, n;
    uint8_t *file = write_file(s, rate, bps, 1, in_pieces, &size);
    size_t payload_bits = (size - MDCTLPC_HEADER_BYTES) * 8;
    CHECK(payload_bits / bits == frames && payload_bits - frames * bits < 8, "payload of %zu bytes for %zu frames",
          size - MDCTLPC_HEADER_BYTES, frames);
    float *y = read_file(file, size, 0, byte_pieces, &n);
    CHECK(n == s->n, "decoded %zu samples, input %zu", n, s->n);
    CHECK(!memcmp(y, direct + N, s->n * sizeof(float)), "container output differs from the frame API");

    /* threads: the same bytes */
    for (int threads = 2; threads <= 7; threads += 5) {
        size_t size_t2;
        uint8_t *file2 = write_file(s, rate, bps, threads, whole, &size_t2);
        CHECK(size_t2 == size && !memcmp(file, file2, size), "%d threads: different file", threads);
        free(file2);
    }

    /* post-processing on: same length, still aligned (correlation with the input) */
    float *p = read_file(file, size, MDCTLPC_POST, whole, &n);
    CHECK(n == s->n, "with post: %zu samples, input %zu", n, s->n);
    double xy = 0, xx = 0, yy = 0;
    for (size_t i = 0; i < n; i++) xy += (double)s->x[i] * p[i], xx += (double)s->x[i] * s->x[i], yy += (double)p[i] * p[i];
    CHECK(xy / sqrt(xx * yy + 1e-20) > 0.5, "with post: correlation %.2f", xy / sqrt(xx * yy + 1e-20));

    /* header */
    mdctlpc_header h;
    CHECK(mdctlpc_header_parse(file, &h) == 0 && h.rate == rate && h.bps == bps && h.samples == s->n &&
              h.frame_bits == bits,
          "header fields");
    file[13] ^= 1;
    CHECK(mdctlpc_header_parse(file, &h) == MDCTLPC_BAD_HEADER, "damaged header accepted");
    CHECK(mdctlpc_reader_create(file, 0, NULL) == NULL, "reader accepted a damaged header");

    /* lost frames: finite, and fading */
    float out[MDCTLPC_MAX_FRAME_SAMPLES];
    double last = 1e30;
    for (int f = 0; f < 6; f++) {
        mdctlpc_decode(d, NULL, 0, out);
        double energy = 0;
        for (int i = 0; i < N; i++) energy += (double)out[i] * out[i];
        CHECK(isfinite(energy) && (f < 2 || energy <= last + 1e-12), "lost frame %d: energy %g", f, energy);
        last = energy;
    }

    printf("%5d Hz %2d kbps: %3d bits/frame, %zu bytes for %.2f s, SNR %.1f dB\n", rate, bps / 1000, bits, size,
           (double)s->n / rate, q);
    free(x), free(direct), free(file), free(y), free(p);
    mdctlpc_encoder_destroy(e);
    mdctlpc_decoder_destroy(d);
}

int main(int argc, char **argv) {
    const char *clip = argc > 1 ? argv[1] : "../data/clips/en-female.wav";
    CHECK(mdctlpc_encoder_create(44100, 12000, NULL) == NULL, "44.1 kHz accepted");
    int error = 0;
    mdctlpc_encoder_create(16000, 1000, &error);
    CHECK(error == MDCTLPC_BAD_BITRATE, "1 kbps accepted");
    CHECK(mdctlpc_frame_bits(24000, 40000) == MDCTLPC_BAD_BITRATE, "40 kbps accepted");

    Signal s16 = load(clip, 16000), s24 = load(clip, 24000);
    const int nb[] = {6000, 8000, 12000, 16000, 32000}, fb[] = {12000, 16000, 24000, 32000};
    for (int i = 0; i < 5; i++) test_rate(&s16, 16000, nb[i]);
    for (int i = 0; i < 4; i++) test_rate(&s24, 24000, fb[i]);

    /* an empty file: header + one frame, decodes to nothing */
    mdctlpc_writer *w = mdctlpc_writer_create(16000, 12000, NULL);
    uint8_t buf[256];
    size_t size = mdctlpc_writer_finish(w, buf), n;
    mdctlpc_writer_destroy(w);
    const size_t whole[4] = {256, 256, 256, 256};
    float *y = read_file(buf, size, MDCTLPC_POST, whole, &n);
    CHECK(n == 0, "empty input decoded to %zu samples", n);
    free(y);

    free(s16.x), free(s24.x);
    if (failures) fprintf(stderr, "%d checks failed\n", failures);
    else printf("all checks passed\n");
    return failures != 0;
}
