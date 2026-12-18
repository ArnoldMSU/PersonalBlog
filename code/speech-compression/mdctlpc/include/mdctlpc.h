/* mdctlpc: the MDCT-domain LPC speech codec with companded sparse pulses, as a library.
 *
 * The codec of the write-up "Speech compression, part 1" (the call demo's default):
 * 20 ms frames, an LPC envelope sent as line spectral frequencies, and the flattened,
 * power-law companded MDCT spectrum sent as a pitch train plus sparse pulses. It runs
 * at 16 kHz (order-10 envelope) or 24 kHz (order-16 envelope), at any bitrate from
 * 6 to 32 kbps; it was tuned and measured at 8, 12 and 16 kbps (16 kHz) and at 12, 16
 * and 24 kbps (24 kHz). Every frame of one stream has the same number of bits.
 *
 * Two layers:
 *
 *   Frames, for real-time use (one packet per 20 ms, as in a call):
 *
 *       mdctlpc_encoder *e = mdctlpc_encoder_create(16000, 12000, &err);
 *       int bytes = mdctlpc_encode(e, pcm, packet);      // pcm: frame_samples floats
 *       mdctlpc_decoder *d = mdctlpc_decoder_create(16000, 12000, MDCTLPC_POST, &err);
 *       mdctlpc_decode(d, packet, bytes, out);           // packet NULL: lost frame
 *
 *   Files (.mlpc), for coding recordings of any length in constant memory: a 32-byte
 *   header, then every frame's bits back to back with no padding between frames, so
 *   frame i starts at bit i * frame_bits of the payload. The writer and the reader take
 *   any block sizes; the reader's output is aligned with the writer's input (the codec
 *   and post-processing delays are removed) and has the same length.
 *
 * All samples are float, nominally in [-1, 1]. Nothing here keeps global state or
 * does I/O, so separate objects may run on separate threads. Build with -pthread, or with -DMDCTLPC_NO_THREADS where there are no threads.
 */
#ifndef MDCTLPC_H
#define MDCTLPC_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MDCTLPC_VERSION_MAJOR 1
#define MDCTLPC_VERSION_MINOR 0
#define MDCTLPC_FORMAT_VERSION 1 /* the .mlpc container; bumped on any bitstream change */

#define MDCTLPC_MIN_BPS 6000
#define MDCTLPC_MAX_BPS 32000
#define MDCTLPC_MAX_FRAME_SAMPLES 480 /* 20 ms at 24 kHz */
#define MDCTLPC_MAX_PACKET_BYTES 80   /* 20 ms at 32 kbps */
#define MDCTLPC_HEADER_BYTES 32

typedef enum {
    MDCTLPC_OK = 0,
    MDCTLPC_BAD_RATE = -1,   /* the sample rate is not 16000 or 24000 */
    MDCTLPC_BAD_BITRATE = -2, /* the bitrate is outside [MDCTLPC_MIN_BPS, MDCTLPC_MAX_BPS] */
    MDCTLPC_BAD_HEADER = -3, /* not an .mlpc file, or its header is damaged */
    MDCTLPC_BAD_VERSION = -4, /* an .mlpc file of a newer format */
    MDCTLPC_NO_MEMORY = -5,
} mdctlpc_error;

/* Decoder options. Post-processing costs no bits and only runs at the decoder. */
enum {
    MDCTLPC_POST_FILTER = 1, /* AMR-style formant + pitch post-filter: less audible noise */
    MDCTLPC_MASTER = 2,      /* speech mastering: spectral smoothing, gentle low-pass, limiter */
    MDCTLPC_POST = MDCTLPC_POST_FILTER | MDCTLPC_MASTER, /* what the call demo plays */
};

const char *mdctlpc_error_text(int error);

/* Samples per 20 ms frame (320 or 480), or 0 for an unsupported rate. */
int mdctlpc_frame_samples(int rate);

/* Bits per frame at this rate and bitrate (at most rate * 20 ms), or a negative error. */
int mdctlpc_frame_bits(int rate, int bps);

/* -------------------------------------------------------------------------------------
 * Frames
 * ------------------------------------------------------------------------------------- */
typedef struct mdctlpc_encoder mdctlpc_encoder;
typedef struct mdctlpc_decoder mdctlpc_decoder;

/* `error` may be NULL. */
mdctlpc_encoder *mdctlpc_encoder_create(int rate, int bps, int *error);
void mdctlpc_encoder_destroy(mdctlpc_encoder *e);

/* One frame of mdctlpc_frame_samples() samples -> one packet; returns its size in bytes
 * ((frame_bits + 7) / 8, the same for every frame). */
int mdctlpc_encode(mdctlpc_encoder *e, const float *pcm, uint8_t *packet);

mdctlpc_decoder *mdctlpc_decoder_create(int rate, int bps, int flags, int *error);
void mdctlpc_decoder_destroy(mdctlpc_decoder *d);

/* One packet -> one frame of samples. packet NULL (or size 0) means it was lost: the
 * decoder fades out the last spectrum. */
void mdctlpc_decode(mdctlpc_decoder *d, const uint8_t *packet, int size, float *pcm);

/* How many samples the decoder's output lags the encoder's input: one frame for the
 * codec, plus the post-processing's look-ahead when it is on. */
int mdctlpc_decoder_delay(const mdctlpc_decoder *d);

/* -------------------------------------------------------------------------------------
 * The .mlpc file
 * ------------------------------------------------------------------------------------- */
/* Header, 32 bytes, little endian:
 *
 *    0  4  magic "MLPC"
 *    4  1  format version (MDCTLPC_FORMAT_VERSION)
 *    5  1  codec: 1 = MDCT-LPC companded pulses
 *    6  2  bits per frame
 *    8  4  sample rate, Hz
 *   12  4  bitrate, bits per second (nominal; the frames use frame_bits * 50)
 *   16  8  samples of the original (0 while unknown, e.g. written to a pipe)
 *   24  4  sample rate of the original before it was resampled (informative, 0 = same)
 *   28  4  CRC-32 of bytes 0..27
 */
typedef struct {
    int format_version, codec, frame_bits, rate, bps, source_rate;
    uint64_t samples;
} mdctlpc_header;

int mdctlpc_header_parse(const uint8_t *bytes, mdctlpc_header *h);
void mdctlpc_header_write(const mdctlpc_header *h, uint8_t *bytes);

/* Writer: samples in, file bytes out. */
typedef struct mdctlpc_writer mdctlpc_writer;

mdctlpc_writer *mdctlpc_writer_create(int rate, int bps, int *error);
void mdctlpc_writer_destroy(mdctlpc_writer *w);

/* Optional, before the first write: code blocks of frames on this many threads (up to
 * 64). The file is bit-identical to a one-thread run. Returns the count in use (1 in a
 * build without threads, e.g. WebAssembly). */
int mdctlpc_writer_set_threads(mdctlpc_writer *w, int threads);

/* Optional, before the first write: recorded in the header. */
void mdctlpc_writer_set_source_rate(mdctlpc_writer *w, int source_rate);

/* The most bytes any mdctlpc_writer_write() of up to n samples, or finish(), can
 * return (call after set_threads, which holds back a block of frames). */
size_t mdctlpc_writer_bound(const mdctlpc_writer *w, size_t n);

/* The first call returns the header (MDCTLPC_HEADER_BYTES, with samples = 0) and then the
 * payload. Returns the bytes written to out. */
size_t mdctlpc_writer_write(mdctlpc_writer *w, const float *pcm, size_t n, uint8_t *out);

/* Codes the rest (padding with silence so the decoder can rebuild every sample) and
 * returns the last bytes. Afterwards the writer refuses more samples. */
size_t mdctlpc_writer_finish(mdctlpc_writer *w, uint8_t *out);

/* The header with the final sample count: write it over the first 32 bytes when the
 * output can seek (a pipe keeps samples = 0, and the reader then returns every
 * decoded sample after the delay, ending with up to two frames of the padding). */
void mdctlpc_writer_header(const mdctlpc_writer *w, uint8_t *bytes);

/* Reader: file bytes in, samples out. */
typedef struct mdctlpc_reader mdctlpc_reader;

/* From the first MDCTLPC_HEADER_BYTES of the file. */
mdctlpc_reader *mdctlpc_reader_create(const uint8_t *header, int flags, int *error);
void mdctlpc_reader_destroy(mdctlpc_reader *r);
const mdctlpc_header *mdctlpc_reader_info(const mdctlpc_reader *r);

/* The most samples mdctlpc_reader_read(size) or finish() can return. */
size_t mdctlpc_reader_bound(const mdctlpc_reader *r, size_t size);

/* Payload bytes (everything after the header) in any pieces -> samples. */
size_t mdctlpc_reader_read(mdctlpc_reader *r, const uint8_t *data, size_t size, float *pcm);

/* After the last payload byte: the samples still held by post-processing. */
size_t mdctlpc_reader_finish(mdctlpc_reader *r, float *pcm);

#ifdef __cplusplus
}
#endif

#endif
