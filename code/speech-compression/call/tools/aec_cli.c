// Runs the echo canceller and noise suppression on raw float32 files (16 kHz):
//     aec_cli mic.f32 ref.f32 out.f32 [tail_ms] [flags]
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "aec.h"

static float *slurp(const char *path, long *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    *n = ftell(f) / 4;
    rewind(f);
    float *x = malloc(*n * 4);
    if (fread(x, 4, *n, f) != (size_t)*n) exit(1);
    fclose(f);
    return x;
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: aec_cli mic.f32 ref.f32 out.f32 [tail_ms] [flags] [rate]\n");
        return 1;
    }
    long n, m;
    float *mic = slurp(argv[1], &n), *ref = slurp(argv[2], &m);
    if (m < n) n = m;
    int tail = argc > 4 ? atoi(argv[4]) : 300;
    int flags = argc > 5 ? atoi(argv[5]) : CLEAN_ECHO | CLEAN_NOISE;
    int rate = argc > 6 ? atoi(argv[6]) : 16000;
    Cleaner *c = cleaner_create(rate, tail, flags);
    int k = cleaner_frame(c);
    float *out = calloc(n, 4);
    clock_t t0 = clock();
    for (long i = 0; i + k <= n; i += k) cleaner_process(c, mic + i, ref + i, out + i);
    double ms = 1000.0 * (clock() - t0) / CLOCKS_PER_SEC;
    fprintf(stderr, "%.3f ms per 10 ms frame\n", ms / (n / k));
    FILE *f = fopen(argv[3], "wb");
    fwrite(out, 4, n, f);
    fclose(f);
    cleaner_destroy(c);
    return 0;
}
