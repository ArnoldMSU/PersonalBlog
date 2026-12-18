/* Packing integers into bytes, and the combinatorial number of a set of positions.
 *
 * Fields are written most significant bit first. A set of K positions out of P is sent
 * as one number below C(P, K) (the "combinadic"), in ceil(log2 C(P, K)) bits: these
 * numbers need more than 64 bits, so they are kept as little big integers.
 */
#ifndef BITS_H
#define BITS_H

#include <stdint.h>

typedef struct {
    uint8_t *buf;
    int pos; /* in bits */
} BitWriter;

typedef struct {
    const uint8_t *buf;
    int pos, size; /* in bits */
} BitReader;

void bits_put(BitWriter *w, uint32_t value, int count);
uint32_t bits_get(BitReader *r, int count);
static inline int bits_bytes(const BitWriter *w) { return (w->pos + 7) / 8; }

/* -------------------------------------------------------------------------------------
 * Big unsigned integers for the combinadic
 * ------------------------------------------------------------------------------------- */
#define BIG_LIMBS 10 /* 320 bits: C(640, 60) fits */

typedef struct {
    uint32_t limb[BIG_LIMBS]; /* little endian */
} Big;

/* Binomial table C(n, k) for n <= P, k <= K. */
typedef struct {
    int P, K;
    Big *c; /* (P + 1) x (K + 1) */
} Binomials;

int binomials_init(Binomials *b, int P, int K);
void binomials_free(Binomials *b);

/* ceil(log2 C(P, K)): bits of a K-subset of P positions. */
int combinadic_bits(const Binomials *b, int P, int K);

/* Positions (any order; sorted in place) <-> their number, written / read in
 * combinadic_bits(P, K) bits. */
void combinadic_put(BitWriter *w, const Binomials *b, int *pos, int K);
void combinadic_get(BitReader *r, const Binomials *b, int *pos, int K);

#endif
