// C interface to the pinned libwhisper for bench/paired.py: one loaded model, one reused state,
// decoding settings identical to `whisper-cli -bs 1 -bo 1 -nt [-nf]` (examples/cli/cli.cpp, v1.8.2).
#include "whisper.h"
#include <chrono>
#include <string>

static std::string g_log;
static void capture(enum ggml_log_level, const char * text, void *) { g_log += text; }

struct resident {
    whisper_context * ctx;
    std::string text, timings;
    double wall_ms = 0;
    int tokens = 0;
};

extern "C" resident * rb_open(const char * model, bool use_gpu) {
    whisper_log_set(capture, nullptr);
    auto params = whisper_context_default_params();
    params.use_gpu = use_gpu;
    params.flash_attn = true;  // whisper-cli default
    auto * ctx = whisper_init_from_file_with_params(model, params);
    return ctx ? new resident{ctx} : nullptr;
}

extern "C" int rb_decode(resident * m, const float * pcm, int n, const char * language,
                         int threads, int audio_ctx, bool fallback) {
    auto p = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    p.language = language;
    p.n_threads = threads;
    p.audio_ctx = audio_ctx;
    p.no_timestamps = true;
    p.print_progress = p.print_realtime = p.print_timestamps = false;
    p.greedy.best_of = 1;
    p.beam_search.beam_size = 1;
    p.temperature = 0.0f;
    p.temperature_inc = fallback ? 0.2f : 0.0f;
    p.entropy_thold = 2.40f;
    p.logprob_thold = -1.00f;
    p.no_speech_thold = 0.6f;

    whisper_reset_timings(m->ctx);
    auto t0 = std::chrono::steady_clock::now();
    // whisper_full returns after the decoder has read back its last logits, so GPU work is finished here
    int rc = whisper_full(m->ctx, p, pcm, n);
    m->wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (rc != 0) return rc;

    m->text.clear();
    m->tokens = 0;
    const whisper_token eot = whisper_token_eot(m->ctx);
    for (int s = 0; s < whisper_full_n_segments(m->ctx); ++s) {
        m->text += whisper_full_get_segment_text(m->ctx, s);
        m->text += ' ';
        for (int t = 0; t < whisper_full_n_tokens(m->ctx, s); ++t)
            m->tokens += whisper_full_get_token_id(m->ctx, s, t) < eot;  // text tokens only
    }
    g_log.clear();
    whisper_print_timings(m->ctx);  // per-call encode/decode totals and cumulative fallbacks
    m->timings = g_log;
    return 0;
}

extern "C" const char * rb_text(resident * m) { return m->text.c_str(); }
extern "C" const char * rb_timings(resident * m) { return m->timings.c_str(); }
extern "C" double rb_wall_ms(resident * m) { return m->wall_ms; }
extern "C" int rb_tokens(resident * m) { return m->tokens; }

extern "C" void rb_close(resident * m) {
    whisper_free(m->ctx);
    delete m;
}
