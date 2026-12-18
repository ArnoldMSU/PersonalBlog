// Echo cancellation and noise suppression (see aec.h), a thin wrapper over speexdsp.
#include "aec.h"

#include <math.h>
#include <stdlib.h>

#include <speex/speex_echo.h>
#include <speex/speex_preprocess.h>

struct Cleaner {
    int frame, flags;
    SpeexEchoState *echo;
    SpeexPreprocessState *pre;
    spx_int16_t *mic, *ref, *out;
};

static void to_pcm16(const float *x, spx_int16_t *y, int n) {
    for (int i = 0; i < n; i++) {
        float v = x[i] * 32768.0f;
        y[i] = (spx_int16_t)(v > 32767.0f ? 32767 : v < -32768.0f ? -32768 : lrintf(v));
    }
}

Cleaner *cleaner_create(int rate, int tail_ms, int flags) {
    Cleaner *c = calloc(1, sizeof *c);
    c->frame = rate / 100;
    c->flags = flags;
    c->mic = calloc(c->frame, sizeof *c->mic);
    c->ref = calloc(c->frame, sizeof *c->ref);
    c->out = calloc(c->frame, sizeof *c->out);
    if (flags & CLEAN_ECHO) {
        c->echo = speex_echo_state_init(c->frame, rate * tail_ms / 1000);
        speex_echo_ctl(c->echo, SPEEX_ECHO_SET_SAMPLING_RATE, &rate);
    }
    c->pre = speex_preprocess_state_init(c->frame, rate);
    int on = 1, off = 0;
    speex_preprocess_ctl(c->pre, SPEEX_PREPROCESS_SET_DENOISE,
                         flags & CLEAN_NOISE ? &on : &off);
    int noise_db = -12; // gentle: -25 dB also ate fricatives and the high band
    speex_preprocess_ctl(c->pre, SPEEX_PREPROCESS_SET_NOISE_SUPPRESS, &noise_db);
    if (flags & CLEAN_LEVEL) {
        float level = 8000; // about -12 dBFS speech
        int gain_db = 20, down_db = -40;
        speex_preprocess_ctl(c->pre, SPEEX_PREPROCESS_SET_AGC, &on);
        speex_preprocess_ctl(c->pre, SPEEX_PREPROCESS_SET_AGC_LEVEL, &level);
        speex_preprocess_ctl(c->pre, SPEEX_PREPROCESS_SET_AGC_MAX_GAIN, &gain_db);
        speex_preprocess_ctl(c->pre, SPEEX_PREPROCESS_SET_AGC_DECREMENT, &down_db);
    }
    if (c->echo) {
        int echo_db = -40, active_db = -15;
        speex_preprocess_ctl(c->pre, SPEEX_PREPROCESS_SET_ECHO_STATE, c->echo);
        speex_preprocess_ctl(c->pre, SPEEX_PREPROCESS_SET_ECHO_SUPPRESS, &echo_db);
        speex_preprocess_ctl(c->pre, SPEEX_PREPROCESS_SET_ECHO_SUPPRESS_ACTIVE, &active_db);
    }
    return c;
}

void cleaner_destroy(Cleaner *c) {
    if (!c) return;
    if (c->echo) speex_echo_state_destroy(c->echo);
    speex_preprocess_state_destroy(c->pre);
    free(c->mic), free(c->ref), free(c->out), free(c);
}

int cleaner_frame(const Cleaner *c) { return c->frame; }

void cleaner_process(Cleaner *c, const float *mic, const float *ref, float *out) {
    to_pcm16(mic, c->mic, c->frame);
    spx_int16_t *y = c->mic;
    if (c->echo) {
        to_pcm16(ref, c->ref, c->frame);
        speex_echo_cancellation(c->echo, c->mic, c->ref, c->out);
        y = c->out;
    }
    if (c->echo || (c->flags & (CLEAN_NOISE | CLEAN_LEVEL))) speex_preprocess_run(c->pre, y);
    for (int i = 0; i < c->frame; i++) out[i] = y[i] / 32768.0f;
}
