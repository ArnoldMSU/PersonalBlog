/* Bit packing and the combinadic: see bits.h. */
#include "bits.h"

#include <stdlib.h>
#include <string.h>

void bits_put(BitWriter *w, uint32_t value, int count) {
    for (int i = count - 1; i >= 0; i--) {
        int byte = w->pos >> 3, bit = 7 - (w->pos & 7);
        if (bit == 7) w->buf[byte] = 0;
        w->buf[byte] |= ((value >> i) & 1u) << bit;
        w->pos++;
    }
}

uint32_t bits_get(BitReader *r, int count) {
    uint32_t v = 0;
    for (int i = 0; i < count; i++) {
        int bit = 0;
        if (r->pos < r->size) bit = (r->buf[r->pos >> 3] >> (7 - (r->pos & 7))) & 1;
        v = (v << 1) | (uint32_t)bit;
        r->pos++;
    }
    return v;
}

/* -------------------------------------------------------------------------------------
 * Big integers
 * ------------------------------------------------------------------------------------- */
static void big_add(Big *out, const Big *a, const Big *b) {
    uint64_t carry = 0;
    for (int i = 0; i < BIG_LIMBS; i++) {
        uint64_t s = (uint64_t)a->limb[i] + b->limb[i] + carry;
        out->limb[i] = (uint32_t)s;
        carry = s >> 32;
    }
}

static void big_sub(Big *out, const Big *a, const Big *b) { /* a >= b */
    int64_t borrow = 0;
    for (int i = 0; i < BIG_LIMBS; i++) {
        int64_t d = (int64_t)a->limb[i] - b->limb[i] - borrow;
        borrow = d < 0;
        out->limb[i] = (uint32_t)(d + (borrow ? (1LL << 32) : 0));
    }
}

static int big_cmp(const Big *a, const Big *b) {
    for (int i = BIG_LIMBS - 1; i >= 0; i--)
        if (a->limb[i] != b->limb[i]) return a->limb[i] < b->limb[i] ? -1 : 1;
    return 0;
}

static int big_bitlen(const Big *a) {
    for (int i = BIG_LIMBS - 1; i >= 0; i--)
        if (a->limb[i])
            for (int b = 31; b >= 0; b--)
                if (a->limb[i] >> b & 1) return 32 * i + b + 1;
    return 0;
}

static int big_bit(const Big *a, int i) { return a->limb[i >> 5] >> (i & 31) & 1; }

static const Big *binom(const Binomials *b, int n, int k) {
    return &b->c[n * (b->K + 1) + k];
}

int binomials_init(Binomials *b, int P, int K) {
    b->P = P, b->K = K;
    b->c = calloc((size_t)(P + 1) * (K + 1), sizeof(Big));
    if (!b->c) return -1;
    for (int n = 0; n <= P; n++) {
        Big *row = &b->c[n * (K + 1)];
        row[0].limb[0] = 1;
        for (int k = 1; k <= K && n > 0; k++)
            big_add(&row[k], binom(b, n - 1, k - 1), binom(b, n - 1, k));
    }
    return 0;
}

void binomials_free(Binomials *b) {
    free(b->c);
    b->c = NULL;
}

int combinadic_bits(const Binomials *b, int P, int K) {
    if (K == 0) return 0;
    Big one = {{1}}, m;
    big_sub(&m, binom(b, P, K), &one);
    return big_bitlen(&m); /* = ceil(log2 C(P, K)) */
}

static int cmp_int(const void *x, const void *y) {
    return *(const int *)x - *(const int *)y;
}

void combinadic_put(BitWriter *w, const Binomials *b, int *pos, int K) {
    qsort(pos, K, sizeof *pos, cmp_int);
    Big idx = {{0}};
    for (int i = 0; i < K; i++) big_add(&idx, &idx, binom(b, pos[i], i + 1));
    for (int i = combinadic_bits(b, b->P, K) - 1; i >= 0; i--) bits_put(w, big_bit(&idx, i), 1);
}

void combinadic_get(BitReader *r, const Binomials *b, int *pos, int K) {
    Big idx = {{0}};
    for (int i = combinadic_bits(b, b->P, K) - 1; i >= 0; i--)
        if (bits_get(r, 1)) idx.limb[i >> 5] |= 1u << (i & 31);
    int c = b->P;
    for (int i = K - 1; i >= 0; i--) { /* largest c with C(c, i + 1) <= idx */
        do c--;
        while (c > i && big_cmp(binom(b, c, i + 1), &idx) > 0);
        if (c < i) c = i;
        big_sub(&idx, &idx, binom(b, c, i + 1));
        pos[i] = c;
    }
}
