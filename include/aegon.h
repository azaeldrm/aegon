#ifndef AEGON_H
#define AEGON_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct aegon_engine aegon_engine_t;
typedef struct aegon_model aegon_model_t;
typedef struct aegon_session aegon_session_t;

typedef enum aegon_backend {
    AEGON_BACKEND_AUTO    = 0,
    AEGON_BACKEND_CPU     = 1,
    AEGON_BACKEND_HEXAGON = 2,
    AEGON_BACKEND_VULKAN  = 3,
    AEGON_BACKEND_HYBRID  = 4,
} aegon_backend_t;

typedef enum aegon_status {
    AEGON_OK                = 0,
    AEGON_ERR_INVALID_ARG   = -1,
    AEGON_ERR_IO            = -2,
    AEGON_ERR_FORMAT        = -3,
    AEGON_ERR_BACKEND       = -4,
    AEGON_ERR_OOM           = -5,
    AEGON_ERR_CONTEXT_FULL  = -6,
    AEGON_ERR_CANCELLED     = -7,
} aegon_status_t;

typedef enum aegon_pack_profile {
    AEGON_PACK_Q4           = 0,
    AEGON_PACK_Q3_M         = 1,
    AEGON_PACK_Q3_S         = 2,
} aegon_pack_profile_t;

typedef enum aegon_speculative_mode {
    AEGON_SPECULATIVE_DEFAULT = 0,  /* engine: read-only env AEGON_SPECULATIVE (else ON); session: inherit engine */
    AEGON_SPECULATIVE_ON      = 1,
    AEGON_SPECULATIVE_OFF     = 2,
} aegon_speculative_mode_t;

/* Engine creation options. Zero-initialised structs preserve default behaviour.
 * Env fallbacks (AEGON_VK_CACHE_PATH, AEGON_MAX_CTX, AEGON_SPECULATIVE) are read-only;
 * the library never writes these env vars at runtime. */
typedef struct aegon_engine_opts {
    aegon_backend_t backend;
    uint32_t num_threads;      /* 0 = auto */
    const char *dsp_lib_dir;   /* directory containing libaegon_dsp_skel.so (optional; applied at most once per process before dlopen(libcdsprpc.so)) */
    const char *vk_cache_path; /* Vulkan pipeline cache file; NULL or "" = default (read-only env AEGON_VK_CACHE_PATH, else temp dir) */
    uint32_t max_context_len;  /* model-load context cap; 0 = default (read-only env AEGON_MAX_CTX, else 8192;
                                * Hexagon/Hybrid default to min(8192, limit) for dense and min(4096, limit) for MoE;
                                * explicit requests above a model's Hexagon limit fail instead of clamping) */
    uint32_t speculative_mode; /* aegon_speculative_mode_t: AEGON_SPECULATIVE_DEFAULT (0), _ON (1), _OFF (2) */
} aegon_engine_opts_t;

typedef struct aegon_session_opts {
    uint32_t max_context_len;  /* 0 = default (2048); larger values are reduced to the loaded model's
                                * context (query the effective value with aegon_session_max_context) */
    float temperature;         /* 0.0 = greedy */
    float top_p;               /* e.g. 0.95 */
    uint32_t top_k;            /* e.g. 64, 0 = disabled */
    uint64_t seed;
    uint32_t speculative_mode; /* aegon_speculative_mode_t: 0 = inherit engine setting, 1 = ON, 2 = OFF.
                                * If a session requests ON when the backend's speculative verification buffers
                                * cannot be reserved (e.g. under tight memory or when unavailable), decoding
                                * falls back cleanly to non-speculative steps. */
} aegon_session_opts_t;

typedef struct aegon_stats {
    aegon_backend_t active_backend;
    uint32_t prefill_tokens;
    double prefill_ms;
    uint32_t decode_tokens;
    double decode_ms;
    uint64_t vtcm_bytes;
} aegon_stats_t;

/* Token callback: return 0 to continue, non-zero to stop generation early. */
typedef int (*aegon_token_cb)(int32_t token_id, const char *piece_utf8, size_t piece_len, void *user_data);

/* Pack progress callback: fraction in [0.0, 1.0], stage text (UTF-8, may be NULL).
 * Return 0 to continue, non-zero to cancel packing. */
typedef int (*aegon_pack_progress_cb)(float fraction, const char *stage, void *user_data);

aegon_status_t aegon_engine_create(const aegon_engine_opts_t *opts, aegon_engine_t **out_engine);
void aegon_engine_destroy(aegon_engine_t *engine);

aegon_status_t aegon_model_load(aegon_engine_t *engine, const char *aegon_path, aegon_model_t **out_model);
void aegon_model_free(aegon_model_t *model);

/* Query the largest context length (in tokens) that `engine`'s backend can load for `model_path`.
 * Metadata-only: does not start the DSP or GPU and does not load weights.
 *
 *   - AEGON_BACKEND_HEXAGON / AEGON_BACKEND_HYBRID:
 *       Returns AEGON_OK and writes the Hexagon DSP VA / kernel limit (> 0).
 *       If the model does not fit on Hexagon at all (or is unsupported by Hexagon),
 *       writes *out_max_context = 0 and returns AEGON_ERR_BACKEND (details in aegon_last_error()).
 *   - AEGON_BACKEND_VULKAN / AEGON_BACKEND_CPU / AEGON_BACKEND_AUTO:
 *       Returns AEGON_OK and writes the model's declared maximum context if present in metadata,
 *       or 0 meaning "no known limit". Because HEXAGON/HYBRID return AEGON_ERR_BACKEND when a
 *       model does not fit, AEGON_OK with *out_max_context == 0 unambiguously means "no known
 *       limit". For AEGON_BACKEND_AUTO, long contexts that exceed the Hexagon limit may run on Vulkan.
 */
aegon_status_t aegon_model_max_context(const aegon_engine_t *engine, const char *model_path, uint32_t *out_max_context);

aegon_status_t aegon_session_create(aegon_model_t *model, const aegon_session_opts_t *opts, aegon_session_t **out_session);
/* Replace the session's sampler in place without resetting KV cache, position, drafter, or spec state.
 * Any already-verified speculative tokens still queued in the session are emitted before the new sampler is used. */
aegon_status_t aegon_session_set_sampling(aegon_session_t *session, float temperature,
                                          float top_p, uint32_t top_k, uint64_t seed);
void aegon_session_reset(aegon_session_t *session);
void aegon_session_destroy(aegon_session_t *session);

/* Return the session's effective context length in tokens (0 if session is NULL). */
uint32_t aegon_session_max_context(const aegon_session_t *session);

aegon_status_t aegon_tokenize(const aegon_model_t *model, const char *text, size_t text_len,
                              int32_t add_bos, int32_t *out_tokens, size_t max_tokens, size_t *out_count);

aegon_status_t aegon_prefill(aegon_session_t *session, const int32_t *tokens, size_t count);
aegon_status_t aegon_decode_step(aegon_session_t *session, int32_t *out_next_token);
aegon_status_t aegon_generate(aegon_session_t *session, const char *prompt, size_t prompt_len,
                              uint32_t max_new_tokens, aegon_token_cb cb, void *user_data);

aegon_status_t aegon_session_get_stats(const aegon_session_t *session, aegon_stats_t *out_stats);
const char *aegon_last_error(void);

/* Cumulative speculative decoding statistics (additive; does not change aegon_stats_t). */
typedef struct aegon_spec_stats {
    uint64_t ngram_rounds;
    uint64_t ngram_drafted;
    uint64_t ngram_accepted;
    uint64_t mtp_rounds;
    uint64_t mtp_drafted;
    uint64_t mtp_accepted;
    uint64_t plain_steps;
    double draft_ms;
    double verify_ms;
    double plain_ms;
} aegon_spec_stats_t;

/* Attach a native MTP draft model directory (Gemma 4 Assistant or Qwen3.5 MTP) to a session,
 * or pass NULL / empty string to detach. Must be called before prefill or after aegon_session_reset. */
aegon_status_t aegon_session_set_draft_model(aegon_session_t *session, const char *draft_model_dir);

/* Retrieve cumulative speculative decoding statistics for a session. */
aegon_status_t aegon_session_get_spec_stats(const aegon_session_t *session, aegon_spec_stats_t *out_stats);

/* Stream-pack a HuggingFace .gguf file (or HF safetensors model dir) to an .aegon v1 archive.
 * Writes to <output_aegon_path>.tmp and renames atomically on completion.
 * If cb returns non-zero, stops promptly, deletes the partial output, and returns AEGON_ERR_CANCELLED. */
aegon_status_t aegon_pack_file(const char *input_gguf_path, const char *output_aegon_path,
                               aegon_pack_profile_t profile, aegon_pack_progress_cb cb, void *user_data);

/* --- Images (additive; text-only callers are unaffected) --- */

/* Put this text in the prompt where each image goes, in order. Remove it from user-typed text. */
#define AEGON_IMAGE_MARKER "<__aegon_image__>"

/* One decoded, upright image: 8-bit R,G,B rows from top to bottom. Only read during the call. */
typedef struct aegon_image {
    const uint8_t *rgb;
    uint32_t width;
    uint32_t height;
    uint32_t stride;           /* bytes per row, 0 = width * 3 */
    uint32_t max_tokens;       /* upper limit on image tokens, 0 = model default */
} aegon_image_t;

typedef struct aegon_vision_stats {
    uint32_t images;           /* images encoded since the last reset */
    uint32_t image_tokens;
    double encode_ms;          /* resize + vision encoder, not included in prefill_ms */
    double load_ms;            /* loading the encoder, once per model, on its first image */
    aegon_backend_t encoder_backend;  /* AEGON_BACKEND_CPU or AEGON_BACKEND_VULKAN */
} aegon_vision_stats_t;

/* 1 if the model file contains a vision encoder, else 0 (also for NULL). */
int32_t aegon_model_has_vision(const aegon_model_t *model);

/* Tokenize and prefill a prompt with images. The number of markers must equal image_count. */
aegon_status_t aegon_session_prefill_multimodal(aegon_session_t *session, const char *prompt, size_t prompt_len,
                                                const aegon_image_t *images, size_t image_count);
/* aegon_generate() with images. image_count may be 0. */
aegon_status_t aegon_generate_multimodal(aegon_session_t *session, const char *prompt, size_t prompt_len,
                                         const aegon_image_t *images, size_t image_count,
                                         uint32_t max_new_tokens, aegon_token_cb cb, void *user_data);
aegon_status_t aegon_session_get_vision_stats(const aegon_session_t *session, aegon_vision_stats_t *out_stats);

/* aegon_pack_file() that also embeds a vision encoder. vision_gguf_path may be NULL for a text-only file. */
aegon_status_t aegon_pack_file_with_vision(const char *input_gguf_path, const char *vision_gguf_path,
                                           const char *output_aegon_path, aegon_pack_profile_t profile,
                                           aegon_pack_progress_cb cb, void *user_data);

/* --- Memory pressure / reclaimable T2 RAM tier trim --- */

/* Trim level semantics match Android ComponentCallbacks2 TRIM_MEMORY_* constants:
 *   - AEGON_TRIM_LEVEL_MODERATE   (10): re-check MemAvailable and shrink T2 if below reserve.
 *   - AEGON_TRIM_LEVEL_UI_HIDDEN  (20): UI hidden; re-check MemAvailable and shrink T2 if needed.
 *   - AEGON_TRIM_LEVEL_BACKGROUND (40) or higher (e.g. TRIM_MEMORY_COMPLETE = 80, onLowMemory()):
 *     immediately release ALL reclaimable T2 RAM chunks across all active sessions via
 *     MADV_DONTNEED + munmap.
 * Thread-safe: safe to call from Android's UI thread while inference runs on a worker thread.
 * Returns total bytes released across active sessions (0 if no T2 chunks were resident). */
#define AEGON_TRIM_LEVEL_MODERATE    10
#define AEGON_TRIM_LEVEL_UI_HIDDEN   20
#define AEGON_TRIM_LEVEL_BACKGROUND  40
#define AEGON_TRIM_LEVEL_COMPLETE    80

uint64_t aegon_trim_memory(int32_t level);

/* --- Mixture-of-experts speed setting --- */

/* Experts to run per token in models loaded after this call. Fewer experts mean less reading and
 * computing per token, at some cost in quality.
 *   0 = default: read-only env AEGON_MOE_TOP_K, else the model's own default (12 for
 *       MiniCPM5-15B-A2.5B, which was trained with 16).
 * A value above the trained count makes aegon_model_load() return AEGON_ERR_INVALID_ARG.
 * Applies to MiniCPM5-15B and other Qwen3.5-family MoE models. Qwen4 and dense models ignore it.
 * Models that are already loaded keep their setting. */
aegon_status_t aegon_engine_set_moe_top_k(aegon_engine_t *engine, uint32_t top_k);

#ifdef __cplusplus
}
#endif

#endif /* AEGON_H */
