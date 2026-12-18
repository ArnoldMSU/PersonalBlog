/* mdctlpc: encode WAV files to .mlpc and back, any length, in constant memory.
 *
 *     mdctlpc encode talk.wav                  # -> talk.mlpc (24 kHz, 16 kbps)
 *     mdctlpc encode -r 16000 -b 12 -j 8 *.wav -d coded/
 *     mdctlpc decode talk.mlpc                 # -> talk.dec.wav, at the codec's rate
 *     mdctlpc decode --rate source talk.mlpc   # back at the original's sample rate
 *     mdctlpc info talk.mlpc
 *
 * Run without arguments for every option.
 */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "mdctlpc.h"
#include "resample.h"
#include "wav.h"

#define CHUNK 16384 /* samples read per step */

static void usage(void) {
    fprintf(stderr,
            "mdctlpc %d.%d: MDCT-LPC speech codec with companded sparse pulses\n"
            "\n"
            "usage:\n"
            "  mdctlpc encode [options] in.wav [more.wav ...]\n"
            "      -r RATE     codec sample rate: 16000 or 24000 (default: 24000 when the\n"
            "                  input has at least 24 kHz, else 16000)\n"
            "      -b KBPS     bitrate, 6 to 32 (default: 16 at 24 kHz, 12 at 16 kHz)\n"
            "      -j N        encode on N threads (default: 1); the file is the same\n"
            "  mdctlpc decode [options] in.mlpc [more.mlpc ...]\n"
            "      --raw       no post-filter and no mastering\n"
            "      --no-master post-filter only\n"
            "      --rate R    output sample rate: a number, or 'source' for the\n"
            "                  original's (default: the codec's)\n"
            "      --float     32-bit float WAV instead of 16-bit\n"
            "  mdctlpc info in.mlpc [more.mlpc ...]\n"
            "\n"
            "common: -o OUT (one input; '-' = standard output), -d DIR (outputs go there),\n"
            "        -q (quiet). Input '-' reads standard input.\n",
            MDCTLPC_VERSION_MAJOR, MDCTLPC_VERSION_MINOR);
}

typedef struct {
    int rate, kbps, threads, flags, out_rate, out_source, is_float, quiet;
    const char *out, *dir;
} Options;

/* "dir/name.ext" for input path with its extension replaced. */
static char *output_path(const Options *o, const char *in, const char *ext) {
    if (o->out) return strdup(o->out);
    const char *base = strrchr(in, '/');
    base = base ? base + 1 : in;
    const char *dot = strrchr(base, '.');
    size_t stem = dot && dot != base ? (size_t)(dot - base) : strlen(base);
    size_t dir = o->dir ? strlen(o->dir) + 1 : (size_t)(base - in);
    char *path = malloc(dir + stem + strlen(ext) + 1);
    if (o->dir) sprintf(path, "%s/", o->dir);
    else memcpy(path, in, dir), path[dir] = 0;
    strncat(path, base, stem);
    strcat(path, ext);
    return path;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int encode_file(const Options *o, const char *in) {
    WavIn wav;
    if (wav_open(&wav, in)) return 1;
    int rate = o->rate ? o->rate : wav.rate >= 24000 ? 24000 : 16000;
    int bps = (o->kbps ? o->kbps : rate == 24000 ? 16 : 12) * 1000;
    int error;
    mdctlpc_writer *w = mdctlpc_writer_create(rate, bps, &error);
    if (!w) {
        fprintf(stderr, "%s: %s\n", in, mdctlpc_error_text(error));
        wav_close(&wav);
        return 1;
    }
    mdctlpc_writer_set_threads(w, o->threads);
    mdctlpc_writer_set_source_rate(w, wav.rate);
    Resampler *rs = wav.rate != rate ? resampler_create(wav.rate, rate) : NULL;

    char *path = output_path(o, in, ".mlpc");
    FILE *f = strcmp(path, "-") ? fopen(path, "wb") : stdout;
    if (!f) {
        fprintf(stderr, "%s: cannot create\n", path);
        return 1;
    }
    size_t cap = CHUNK * (size_t)rate / wav.rate + 4;
    float *x = malloc(sizeof(float) * CHUNK), *y = malloc(sizeof(float) * cap);
    uint8_t *bytes = malloc(mdctlpc_writer_bound(w, cap));
    uint64_t in_samples = 0, size = 0;
    double t0 = now();
    int status = 0;
    for (size_t n; (n = wav_read(&wav, x, CHUNK)) > 0;) {
        in_samples += n;
        const float *pcm = x;
        if (rs) n = (size_t)resampler_run(rs, x, (int)n, y), pcm = y;
        size_t k = mdctlpc_writer_write(w, pcm, n, bytes);
        if (fwrite(bytes, 1, k, f) != k) status = 1;
        size += k;
    }
    size_t k = mdctlpc_writer_finish(w, bytes);
    if (fwrite(bytes, 1, k, f) != k) status = 1;
    size += k;
    if (f != stdout && fseek(f, 0, SEEK_SET) == 0) { /* the header with the final length */
        mdctlpc_writer_header(w, bytes);
        if (fwrite(bytes, 1, MDCTLPC_HEADER_BYTES, f) != MDCTLPC_HEADER_BYTES) status = 1;
    }
    if (f == stdout ? fflush(f) : fclose(f)) status = 1;
    if (status) fprintf(stderr, "%s: write failed\n", path);
    double seconds = (double)in_samples / wav.rate, took = now() - t0;
    if (!o->quiet && !status) {
        double wav_bytes = (double)in_samples * wav.channels * wav.bits / 8 + 44;
        fprintf(stderr, "%s -> %s: %.1f s, %d Hz, %.2f kbps, %llu bytes (%.0fx smaller than the WAV), %.0fx real time\n",
                in, path, seconds, rate, mdctlpc_frame_bits(rate, bps) * 50 / 1000.0,
                (unsigned long long)size, wav_bytes / size, seconds / (took + 1e-9));
    }
    free(x), free(y), free(bytes), free(path);
    if (rs) resampler_destroy(rs);
    mdctlpc_writer_destroy(w);
    wav_close(&wav);
    return status;
}

static int read_header(FILE *f, const char *in, uint8_t *head, mdctlpc_header *h) {
    if (fread(head, 1, MDCTLPC_HEADER_BYTES, f) != MDCTLPC_HEADER_BYTES) {
        fprintf(stderr, "%s: too short for an .mlpc file\n", in);
        return 1;
    }
    int status = mdctlpc_header_parse(head, h);
    if (status) fprintf(stderr, "%s: %s\n", in, mdctlpc_error_text(status));
    return status != 0;
}

static int decode_file(const Options *o, const char *in) {
    FILE *f = strcmp(in, "-") ? fopen(in, "rb") : stdin;
    if (!f) {
        fprintf(stderr, "%s: cannot open\n", in);
        return 1;
    }
    uint8_t head[MDCTLPC_HEADER_BYTES];
    mdctlpc_header h;
    int error;
    mdctlpc_reader *r = NULL;
    if (!read_header(f, in, head, &h) && !(r = mdctlpc_reader_create(head, o->flags, &error)))
        fprintf(stderr, "%s: %s\n", in, mdctlpc_error_text(error));
    if (!r) {
        if (f != stdin) fclose(f);
        return 1;
    }
    int out_rate = o->out_source && h.source_rate ? h.source_rate : o->out_rate ? o->out_rate : h.rate;
    Resampler *rs = out_rate != h.rate ? resampler_create(h.rate, out_rate) : NULL;
    char *path = output_path(o, in, ".dec.wav");
    WavOut wav;
    if (wav_create(&wav, path, out_rate, o->is_float)) return 1;

    size_t cap = mdctlpc_reader_bound(r, CHUNK);
    uint8_t *bytes = malloc(CHUNK);
    float *x = malloc(sizeof(float) * cap), *y = malloc(sizeof(float) * (cap * (size_t)out_rate / h.rate + 4));
    double t0 = now();
    int status = 0;
    for (int last = 0; !last;) {
        size_t got = fread(bytes, 1, CHUNK, f), n;
        if (got) n = mdctlpc_reader_read(r, bytes, got, x);
        else n = mdctlpc_reader_finish(r, x), last = 1;
        const float *pcm = x;
        if (rs) n = (size_t)resampler_run(rs, x, (int)n, y), pcm = y;
        if (wav_write(&wav, pcm, n)) status = 1;
    }
    if (wav_finish(&wav)) status = 1;
    if (status) fprintf(stderr, "%s: write failed\n", path);
    double seconds = (double)wav.frames / out_rate, took = now() - t0;
    if (!o->quiet && !status)
        fprintf(stderr, "%s -> %s: %.1f s at %d Hz%s, %.0fx real time\n", in, path, seconds, out_rate,
                o->flags == MDCTLPC_POST ? "" : o->flags ? " (post-filter only)" : " (no post-processing)",
                seconds / (took + 1e-9));
    free(bytes), free(x), free(y), free(path);
    if (rs) resampler_destroy(rs);
    mdctlpc_reader_destroy(r);
    if (f != stdin) fclose(f);
    return status;
}

static int info_file(const char *in) {
    FILE *f = strcmp(in, "-") ? fopen(in, "rb") : stdin;
    if (!f) {
        fprintf(stderr, "%s: cannot open\n", in);
        return 1;
    }
    uint8_t head[MDCTLPC_HEADER_BYTES];
    mdctlpc_header h;
    int bad = read_header(f, in, head, &h);
    if (!bad) {
        double kbps = h.frame_bits * 50 / 1000.0;
        printf("%s: format %d, %d Hz, %d bits per 20 ms frame (%.2f kbps, nominal %d)", in, h.format_version,
               h.rate, h.frame_bits, kbps, h.bps / 1000);
        if (h.samples) printf(", %.2f s", (double)h.samples / h.rate);
        if (h.source_rate) printf(", original at %d Hz", h.source_rate);
        printf("\n");
    }
    if (f != stdin) fclose(f);
    return bad;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        usage();
        return 2;
    }
    const char *mode = argv[1];
    Options o = {0};
    o.threads = 1, o.flags = MDCTLPC_POST;
    const char *inputs[4096];
    int count = 0;
    for (int i = 2; i < argc; i++) {
        const char *a = argv[i];
        int more = i + 1 < argc;
        if (!strcmp(a, "-r") && more) o.rate = atoi(argv[++i]);
        else if (!strcmp(a, "-b") && more) o.kbps = atoi(argv[++i]);
        else if (!strcmp(a, "-j") && more) o.threads = atoi(argv[++i]);
        else if (!strcmp(a, "-o") && more) o.out = argv[++i];
        else if (!strcmp(a, "-d") && more) o.dir = argv[++i];
        else if (!strcmp(a, "-q")) o.quiet = 1;
        else if (!strcmp(a, "--raw")) o.flags = 0;
        else if (!strcmp(a, "--no-master")) o.flags = MDCTLPC_POST_FILTER;
        else if (!strcmp(a, "--float")) o.is_float = 1;
        else if (!strcmp(a, "--rate") && more) {
            a = argv[++i];
            if (!strcmp(a, "source")) o.out_source = 1;
            else o.out_rate = atoi(a);
        } else if (a[0] == '-' && a[1]) {
            fprintf(stderr, "unknown option %s\n", a);
            usage();
            return 2;
        } else if (count < 4096) inputs[count++] = a;
    }
    if (!count || (o.out && count > 1)) {
        fprintf(stderr, count ? "-o takes one input; use -d for many\n" : "no input files\n");
        return 2;
    }
    if (o.out_rate && (o.out_rate < 8000 || o.out_rate > 192000)) {
        fprintf(stderr, "--rate must be 8000 to 192000, or 'source'\n");
        return 2;
    }
    if (o.dir && mkdir(o.dir, 0777) && errno != EEXIST) {
        fprintf(stderr, "%s: cannot create the directory\n", o.dir);
        return 1;
    }
    int failed = 0;
    for (int i = 0; i < count; i++) {
        if (!strcmp(mode, "encode")) failed += encode_file(&o, inputs[i]);
        else if (!strcmp(mode, "decode")) failed += decode_file(&o, inputs[i]);
        else if (!strcmp(mode, "info")) failed += info_file(inputs[i]);
        else {
            usage();
            return 2;
        }
    }
    return failed ? 1 : 0;
}
