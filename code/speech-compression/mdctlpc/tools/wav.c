/* WAV in pieces: see wav.h. */
#include "wav.h"

#include <stdlib.h>
#include <string.h>

static uint32_t le32(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }
static uint16_t le16(const uint8_t *p) { return (uint16_t)(p[0] | p[1] << 8); }

static int fail(WavIn *w, const char *path, const char *why) {
    fprintf(stderr, "%s: %s\n", path, why);
    if (w->f && w->f != stdin) fclose(w->f);
    w->f = NULL;
    return -1;
}

/* Skips n bytes, also on a pipe. */
static int skip(FILE *f, uint32_t n) {
    uint8_t buf[4096];
    while (n > 0) {
        size_t take = n < sizeof buf ? n : sizeof buf;
        if (fread(buf, 1, take, f) != take) return -1;
        n -= (uint32_t)take;
    }
    return 0;
}

int wav_open(WavIn *w, const char *path) {
    memset(w, 0, sizeof *w);
    w->f = strcmp(path, "-") ? fopen(path, "rb") : stdin;
    if (!w->f) return fail(w, path, "cannot open");
    uint8_t h[12], c[8], fmt[40];
    if (fread(h, 1, 12, w->f) != 12 || memcmp(h, "RIFF", 4) || memcmp(h + 8, "WAVE", 4))
        return fail(w, path, "not a WAV file");
    int have_fmt = 0;
    for (;;) {
        if (fread(c, 1, 8, w->f) != 8) return fail(w, path, "no audio data");
        uint32_t size = le32(c + 4);
        if (!memcmp(c, "fmt ", 4)) {
            uint32_t take = size < sizeof fmt ? size : sizeof fmt;
            if (size < 16 || fread(fmt, 1, take, w->f) != take || skip(w->f, size - take + (size & 1)))
                return fail(w, path, "bad format chunk");
            int tag = le16(fmt);
            if (tag == 0xfffe && size >= 26) tag = le16(fmt + 24); /* extensible: the sub-format */
            w->channels = le16(fmt + 2), w->rate = (int)le32(fmt + 4), w->bits = le16(fmt + 14);
            w->is_float = tag == 3;
            if (!(tag == 1 || tag == 3) || w->channels < 1 ||
                !(w->is_float ? w->bits == 32 || w->bits == 64 : w->bits >= 8 && w->bits <= 32 && w->bits % 8 == 0))
                return fail(w, path, "only integer or float PCM is supported");
            have_fmt = 1;
        } else if (!memcmp(c, "data", 4)) {
            if (!have_fmt) return fail(w, path, "audio data before its format");
            size_t frame = (size_t)w->channels * (w->bits / 8);
            /* 0 or 0xffffffff: written by a stream that did not know the length */
            w->frames = size && size != 0xffffffffu ? size / frame : UINT64_MAX;
            w->left = w->frames;
            return 0;
        } else if (skip(w->f, size + (size & 1))) {
            return fail(w, path, "truncated");
        }
    }
}

size_t wav_read(WavIn *w, float *out, size_t n) {
    if (n > w->left) n = (size_t)w->left;
    size_t width = (size_t)w->bits / 8, frame = width * w->channels;
    if (w->raw_cap < n * frame) {
        free(w->raw);
        w->raw_cap = n * frame;
        w->raw = malloc(w->raw_cap);
        if (!w->raw) return w->raw_cap = 0;
    }
    size_t got = fread(w->raw, frame, n, w->f);
    w->left = got < n ? 0 : w->left - got;
    for (size_t i = 0; i < got; i++) {
        double sum = 0;
        for (int ch = 0; ch < w->channels; ch++) {
            const uint8_t *p = w->raw + i * frame + ch * width;
            double v;
            if (w->is_float && w->bits == 32) {
                float f;
                memcpy(&f, p, 4);
                v = f;
            } else if (w->is_float) {
                double d;
                memcpy(&d, p, 8);
                v = d;
            } else if (w->bits == 8) {
                v = (p[0] - 128) / 128.0; /* 8-bit WAV is unsigned */
            } else {
                int32_t s = 0;
                for (size_t b = 0; b < width; b++) s |= (int32_t)((uint32_t)p[b] << (8 * (4 - width + b)));
                v = s / 2147483648.0; /* left-aligned in 32 bits: sign comes for free */
            }
            sum += v;
        }
        out[i] = (float)(sum / w->channels);
    }
    return got;
}

void wav_close(WavIn *w) {
    if (w->f && w->f != stdin) fclose(w->f);
    free(w->raw);
    memset(w, 0, sizeof *w);
}

static void put32(uint8_t *p, uint32_t v) { p[0] = (uint8_t)v, p[1] = (uint8_t)(v >> 8), p[2] = (uint8_t)(v >> 16), p[3] = (uint8_t)(v >> 24); }
static void put16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v, p[1] = (uint8_t)(v >> 8); }

static void header(uint8_t *h, int rate, int is_float, uint64_t frames) {
    int width = is_float ? 4 : 2;
    uint64_t bytes = frames * width;
    uint32_t data = frames == UINT64_MAX || bytes > 0xffffffffu - 36 ? 0xffffffffu : (uint32_t)bytes;
    memcpy(h, "RIFF", 4), put32(h + 4, data == 0xffffffffu ? data : data + 36), memcpy(h + 8, "WAVEfmt ", 8);
    put32(h + 16, 16), put16(h + 20, is_float ? 3 : 1), put16(h + 22, 1), put32(h + 24, (uint32_t)rate);
    put32(h + 28, (uint32_t)(rate * width)), put16(h + 32, (uint16_t)width), put16(h + 34, (uint16_t)(8 * width));
    memcpy(h + 36, "data", 4), put32(h + 40, data);
}

int wav_create(WavOut *w, const char *path, int rate, int is_float) {
    memset(w, 0, sizeof *w);
    w->f = strcmp(path, "-") ? fopen(path, "wb") : stdout;
    if (!w->f) {
        fprintf(stderr, "%s: cannot create\n", path);
        return -1;
    }
    w->rate = rate, w->is_float = is_float;
    uint8_t h[44];
    header(h, rate, is_float, UINT64_MAX);
    return fwrite(h, 1, 44, w->f) == 44 ? 0 : -1;
}

int wav_write(WavOut *w, const float *x, size_t n) {
    if (w->is_float) {
        if (fwrite(x, 4, n, w->f) != n) return -1; /* little-endian hosts */
    } else {
        int16_t buf[4096];
        for (size_t i = 0; i < n;) {
            size_t take = n - i < 4096 ? n - i : 4096;
            for (size_t k = 0; k < take; k++) {
                float v = x[i + k] * 32768.0f;
                buf[k] = (int16_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : (v < 0 ? v - 0.5f : v + 0.5f));
            }
            if (fwrite(buf, 2, take, w->f) != take) return -1;
            i += take;
        }
    }
    w->frames += n;
    return 0;
}

int wav_finish(WavOut *w) {
    int status = 0;
    if (w->f != stdout && fseek(w->f, 0, SEEK_SET) == 0) {
        uint8_t h[44];
        header(h, w->rate, w->is_float, w->frames);
        status = fwrite(h, 1, 44, w->f) == 44 ? 0 : -1;
    }
    if (w->f == stdout) fflush(stdout);
    else if (fclose(w->f)) status = -1;
    w->f = NULL;
    return status;
}
