/* Decoder-side post-processing, streaming: the AMR-style post-filter and the speech
 * mastering of the write-up (codecflow/post.py: postprocess(..., learned) and
 * master(**master-v4)), rebuilt to run block by block during a call.
 *
 * Neither costs bits. The STFT stages are the same maths frame for frame; what the
 * offline version does on the whole clip at once (its RMS, a zero-phase filter over the
 * whole file) is replaced by running estimates. The output is `delay` samples late.
 */
#ifndef POST_H
#define POST_H

typedef struct Post Post;

/* POST_BINS: the post-filter's learned part trained on the bins coder (16 kHz).
 * POST_PLAIN: no learned part, the AMR-style chain alone (best for pulses v2). */
enum { POST_FILTER = 1, POST_MASTER = 2, POST_BINS = 4, POST_PLAIN = 8 };

struct Post {
    int rate, flags, delay;
    void *impl;
};

/* `block`: the size of the blocks post_process() will get (sets the smallest delay). */
Post *post_create(int rate, int flags, int block);
void post_destroy(Post *p);

/* In place, any block size. */
void post_process(Post *p, float *x, int n);

#endif
