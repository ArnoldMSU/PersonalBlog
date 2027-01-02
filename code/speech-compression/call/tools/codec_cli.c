/* Runs one codec over a file of raw float32 samples, for the parity checks.
 *
 *     cc -O2 -Icodec tools/codec_cli.c codec/[a-z]*.c -lm -o build/codec_cli
 *     build/codec_cli pulses 16000 12000 in.f32 out.f32
 *
 * The input is padded with zeros to whole frames plus one, so the decoder flushes what
 * it holds; the output is shifted back by the codec's delay, so out[i] matches in[i].
 * neural needs its model file: NEURAL_MODEL=web/neural-16k.bin; NEURAL_NOISE=0 feeds the
 * network zeros instead of noise, for an exact comparison.
 *
 * Prints the frames, the bytes and the encoder time per frame.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "codec.h"
#include "neural.h"
#include "post.h"

extern int wax_noise, bins_noise; /* WAX_NOISE=0, BINS_NOISE=0: no noise fill, for an exact comparison */

int main(int argc, char **argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s mulaw|wax|pulses|pulses2|bins|neural rate bps in.f32 out.f32 [post|master|both]\n", argv[0]);
        return 1;
    }
    CodecKind kind = !strcmp(argv[1], "mulaw") ? CODEC_MULAW
                     : !strcmp(argv[1], "wax")  ? CODEC_WAX
                     : !strcmp(argv[1], "bins") ? CODEC_BINS
                     : !strcmp(argv[1], "neural") ? CODEC_NEURAL
                     : !strcmp(argv[1], "pulses2") ? CODEC_PULSES_V2
                                                : CODEC_PULSES;
    int rate = atoi(argv[2]), bps = atoi(argv[3]);
    int flags = 0;
    if (argc > 6) flags = !strcmp(argv[6], "post") ? POST_FILTER : !strcmp(argv[6], "master") ? POST_MASTER : POST_FILTER | POST_MASTER;
    if (getenv("WAX_NOISE")) wax_noise = atoi(getenv("WAX_NOISE"));
    if (getenv("BINS_NOISE")) bins_noise = atoi(getenv("BINS_NOISE"));
    if (getenv("NEURAL_NOISE")) neural_noise = atoi(getenv("NEURAL_NOISE"));
    if (getenv("NEURAL_MODEL")) {
        FILE *m = fopen(getenv("NEURAL_MODEL"), "rb");
        if (!m) return 1;
        fseek(m, 0, SEEK_END);
        long size = ftell(m);
        fseek(m, 0, SEEK_SET);
        uint8_t *file = malloc(size);
        if (fread(file, 1, size, m) != (size_t)size || !neural_load(file, (int)size)) return 1;
        free(file), fclose(m);
    }
    Codec *c = codec_create(kind, rate, bps);
    if (!c) return 1;
    if (flags && kind == CODEC_BINS) flags |= POST_BINS;
    if (flags && kind == CODEC_PULSES_V2) flags |= POST_PLAIN;
    Post *post = flags ? post_create(rate, flags, c->frame) : NULL;

    FILE *f = fopen(argv[4], "rb");
    fseek(f, 0, SEEK_END);
    long n = ftell(f) / 4;
    fseek(f, 0, SEEK_SET);
    int frames = (int)((n + c->frame - 1) / c->frame) + 1;
    int lag = c->delay + (post ? post->delay : 0);
    frames += (lag + c->frame - 1) / c->frame;
    float *x = calloc((size_t)frames * c->frame, sizeof(float));
    float *y = calloc((size_t)frames * c->frame, sizeof(float));
    if (fread(x, sizeof(float), n, f) != (size_t)n) return 1;
    fclose(f);

    uint8_t bytes[4096];
    long total = 0;
    double enc_time = 0, dec_time = 0;
    for (int t = 0; t < frames; t++) {
        clock_t t0 = clock();
        int size = c->encode(c, x + (size_t)t * c->frame, bytes);
        enc_time += (double)(clock() - t0) / CLOCKS_PER_SEC;
        total += size;
        t0 = clock();
        c->decode(c, bytes, size, y + (size_t)t * c->frame);
        dec_time += (double)(clock() - t0) / CLOCKS_PER_SEC;
        if (post) post_process(post, y + (size_t)t * c->frame, c->frame);
    }
    f = fopen(argv[5], "wb");
    fwrite(y + lag, sizeof(float), n, f);
    fclose(f);
    printf("frames %d bytes %ld kbps %.2f encode %.2f decode %.2f ms/frame delay %d\n", frames, total,
           total * 8.0 / frames / c->frame * rate / 1000, 1000 * enc_time / frames, 1000 * dec_time / frames, lag);
    codec_destroy(c);
    return 0;
}
