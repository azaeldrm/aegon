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

/** Hardware execution backend selection. */
typedef enum aegon_backend {
    AEGON_BACKEND_AUTO    = 0,
    AEGON_BACKEND_CPU     = 1,
    AEGON_BACKEND_HEXAGON = 2,
    AEGON_BACKEND_VULKAN  = 3,
    AEGON_BACKEND_HYBRID  = 4,
} aegon_backend_t;

/** Return status codes for C ABI calls; details are available via aegon_last_error(). */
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

/** Quantization profiles for packing models into .aegon archives. */
typedef enum aegon_pack_profile {
    AEGON_PACK_Q4           = 0,
    AEGON_PACK_Q3_M         = 1,
    AEGON_PACK_Q3_S         = 2,
} aegon_pack_profile_t;

/** Speculative decoding mode for engines and sessions. */
typedef enum aegon_speculative_mode {
    /** Engine: read-only env AEGON_SPECULATIVE (else ON); session: inherit engine. */
    AEGON_SPECULATIVE_DEFAULT = 0,
    AEGON_SPECULATIVE_ON      = 1,
    AEGON_SPECULATIVE_OFF     = 2,
} aegon_speculative_mode_t;

/**
 * Engine creation options. Zero-initialized structs preserve defaults.
 * Env fallbacks (AEGON_VK_CACHE_PATH, AEGON_MAX_CTX, AEGON_SPECULATIVE) are read-only.
 */
typedef struct aegon_engine_opts {
    /** Preferred execution backend (0 = AEGON_BACKEND_AUTO). */
    aegon_backend_t backend;
    /** CPU worker thread count; 0 = auto. */
    uint32_t num_threads;
    /**
     * Directory containing libaegon_dsp_skel.so (optional).
     * Applied at most once per process before loading libcdsprpc.so.
     */
    const char *dsp_lib_dir;
    /** Vulkan pipeline cache file; NULL or "" uses read-only env AEGON_VK_CACHE_PATH else temp dir. */
    const char *vk_cache_path;
    /**
     * Model-load context cap in tokens; 0 = read-only env AEGON_MAX_CTX else 8192 (4096 for MoE on
     * Hexagon/Hybrid, capped to model limit). Explicit requests above a model's Hexagon limit fail.
     */
    uint32_t max_context_len;
    /** aegon_speculative_mode_t: AEGON_SPECULATIVE_DEFAULT (0), _ON (1), or _OFF (2). */
    uint32_t speculative_mode;
} aegon_engine_opts_t;

/** Session creation options. Zero-initialized structs preserve defaults. */
typedef struct aegon_session_opts {
    /** Context length in tokens; 0 = 2048. Larger values clamp to the loaded model's context. */
    uint32_t max_context_len;
    /** Sampling temperature; 0.0 selects greedy decoding. */
    float temperature;
    /** Nucleus sampling cumulative probability threshold (e.g. 0.95). */
    float top_p;
    /** Top-k sampling cutoff (e.g. 64); 0 disables top-k filtering. */
    uint32_t top_k;
    /** PRNG seed for stochastic sampling. */
    uint64_t seed;
    /**
     * aegon_speculative_mode_t: 0 = inherit engine, 1 = ON, 2 = OFF.
     * Falls back cleanly to non-speculative steps if verification buffers cannot be reserved.
     */
    uint32_t speculative_mode;
} aegon_session_opts_t;

/** Cumulative prefill and decode performance statistics for a session. */
typedef struct aegon_stats {
    aegon_backend_t active_backend;
    uint32_t prefill_tokens;
    double prefill_ms;
    uint32_t decode_tokens;
    double decode_ms;
    uint64_t vtcm_bytes;
} aegon_stats_t;

/** Token callback: return 0 to continue, non-zero to stop generation early. */
typedef int (*aegon_token_cb)(int32_t token_id, const char *piece_utf8, size_t piece_len, void *user_data);

/**
 * Pack progress callback: fraction in [0.0, 1.0], stage text (UTF-8, may be NULL).
 * Return 0 to continue, non-zero to cancel packing.
 */
typedef int (*aegon_pack_progress_cb)(float fraction, const char *stage, void *user_data);

aegon_status_t aegon_engine_create(const aegon_engine_opts_t *opts, aegon_engine_t **out_engine);
void aegon_engine_destroy(aegon_engine_t *engine);

aegon_status_t aegon_model_load(aegon_engine_t *engine, const char *aegon_path, aegon_model_t **out_model);
void aegon_model_free(aegon_model_t *model);

/**
 * Query max loadable context length (tokens) for model_path without loading weights or backends.
 * HEXAGON/HYBRID write the DSP limit (> 0), or 0 with AEGON_ERR_BACKEND if the model cannot fit.
 * VULKAN/CPU/AUTO return AEGON_OK with metadata max context, or 0 for no known limit.
 */
aegon_status_t aegon_model_max_context(const aegon_engine_t *engine, const char *model_path, uint32_t *out_max_context);

aegon_status_t aegon_session_create(aegon_model_t *model, const aegon_session_opts_t *opts, aegon_session_t **out_session);

/**
 * Replace the session sampler without resetting KV cache, position, drafter, or spec state.
 * Already-verified speculative tokens still queued emit before the new sampler is used.
 */
aegon_status_t aegon_session_set_sampling(aegon_session_t *session, float temperature,
                                          float top_p, uint32_t top_k, uint64_t seed);
void aegon_session_reset(aegon_session_t *session);
void aegon_session_destroy(aegon_session_t *session);

/** Return the session's effective context length in tokens (0 if session is NULL). */
uint32_t aegon_session_max_context(const aegon_session_t *session);

aegon_status_t aegon_tokenize(const aegon_model_t *model, const char *text, size_t text_len,
                              int32_t add_bos, int32_t *out_tokens, size_t max_tokens, size_t *out_count);

aegon_status_t aegon_prefill(aegon_session_t *session, const int32_t *tokens, size_t count);
aegon_status_t aegon_decode_step(aegon_session_t *session, int32_t *out_next_token);
aegon_status_t aegon_generate(aegon_session_t *session, const char *prompt, size_t prompt_len,
                              uint32_t max_new_tokens, aegon_token_cb cb, void *user_data);

aegon_status_t aegon_session_get_stats(const aegon_session_t *session, aegon_stats_t *out_stats);
const char *aegon_last_error(void);

/** Cumulative speculative decoding statistics for a session. */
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

/**
 * Attach a native MTP draft model directory to a session, or pass NULL or "" to detach.
 * Must be called before prefill or after aegon_session_reset().
 */
aegon_status_t aegon_session_set_draft_model(aegon_session_t *session, const char *draft_model_dir);

/** Retrieve cumulative speculative decoding statistics for a session. */
aegon_status_t aegon_session_get_spec_stats(const aegon_session_t *session, aegon_spec_stats_t *out_stats);

/**
 * Stream-pack a .gguf file or safetensors directory into an .aegon archive atomically.
 * Non-zero callback return cancels, deletes partial output, and returns AEGON_ERR_CANCELLED.
 */
aegon_status_t aegon_pack_file(const char *input_gguf_path, const char *output_aegon_path,
                               aegon_pack_profile_t profile, aegon_pack_progress_cb cb, void *user_data);

/** Put this text in the prompt where each image goes, in order; strip from untrusted user text. */
#define AEGON_IMAGE_MARKER "<__aegon_image__>"

/** Decoded, upright 8-bit RGB image (top-to-bottom rows). Only read during the call. */
typedef struct aegon_image {
    const uint8_t *rgb;
    uint32_t width;
    uint32_t height;
    /** Bytes per row; 0 = width * 3. */
    uint32_t stride;
    /** Upper limit on image tokens; 0 = model default. */
    uint32_t max_tokens;
} aegon_image_t;

/** Cumulative vision encoder statistics for a session. */
typedef struct aegon_vision_stats {
    /** Images encoded since the last session reset. */
    uint32_t images;
    uint32_t image_tokens;
    /** Resize and vision encode time in milliseconds (excluded from prefill_ms). */
    double encode_ms;
    /** One-time vision encoder load time in milliseconds on the first image per model. */
    double load_ms;
    /** Backend that ran the vision encoder (AEGON_BACKEND_CPU or AEGON_BACKEND_VULKAN). */
    aegon_backend_t encoder_backend;
} aegon_vision_stats_t;

/** Return 1 if the model contains a vision encoder, else 0 (also for NULL). */
int32_t aegon_model_has_vision(const aegon_model_t *model);

/** Tokenize and prefill a prompt with images; marker count must equal image_count. */
aegon_status_t aegon_session_prefill_multimodal(aegon_session_t *session, const char *prompt, size_t prompt_len,
                                                const aegon_image_t *images, size_t image_count);
/** Like aegon_generate() with images; image_count may be 0. */
aegon_status_t aegon_generate_multimodal(aegon_session_t *session, const char *prompt, size_t prompt_len,
                                         const aegon_image_t *images, size_t image_count,
                                         uint32_t max_new_tokens, aegon_token_cb cb, void *user_data);
aegon_status_t aegon_session_get_vision_stats(const aegon_session_t *session, aegon_vision_stats_t *out_stats);

/** Like aegon_pack_file() with an optional vision encoder GGUF (NULL for text-only). */
aegon_status_t aegon_pack_file_with_vision(const char *input_gguf_path, const char *vision_gguf_path,
                                           const char *output_aegon_path, aegon_pack_profile_t profile,
                                           aegon_pack_progress_cb cb, void *user_data);

/** Trim level (Android TRIM_MEMORY_RUNNING_MODERATE): shrink reclaimable RAM if below reserve. */
#define AEGON_TRIM_LEVEL_MODERATE    10
/** Trim level (Android TRIM_MEMORY_UI_HIDDEN): shrink reclaimable RAM if needed. */
#define AEGON_TRIM_LEVEL_UI_HIDDEN   20
/** Trim level (Android TRIM_MEMORY_BACKGROUND): release all reclaimable RAM chunks immediately. */
#define AEGON_TRIM_LEVEL_BACKGROUND  40
/** Trim level (Android TRIM_MEMORY_COMPLETE): release all reclaimable RAM chunks immediately. */
#define AEGON_TRIM_LEVEL_COMPLETE    80

/**
 * Reclaim memory across active sessions according to level (AEGON_TRIM_LEVEL_*).
 * Thread-safe; safe to call from the UI thread during inference. Returns bytes released.
 */
uint64_t aegon_trim_memory(int32_t level);

/**
 * Set active MoE experts per token for models loaded after this call (0 = AEGON_MOE_TOP_K else default).
 * Values above a model's trained count fail aegon_model_load() with AEGON_ERR_INVALID_ARG.
 * Ignored by dense models and models already loaded.
 */
aegon_status_t aegon_engine_set_moe_top_k(aegon_engine_t *engine, uint32_t top_k);

/**
 * Set loop count (1..max) and attention cache sharing (0 = per-loop, 1 = shared) for looped models.
 * Returns AEGON_ERR_INVALID_ARG if out of range, unsupported, or session has history (reset first).
 * The setting survives aegon_session_reset().
 */
aegon_status_t aegon_session_set_loops(aegon_session_t *session, uint32_t loops,
                                       int32_t share_attention_cache);

/**
 * Query active and maximum loop counts for a session (models without loops report 1 and 1).
 * Either out pointer may be NULL.
 */
aegon_status_t aegon_session_get_loops(const aegon_session_t *session, uint32_t *out_loops,
                                       uint32_t *out_max_loops);

#ifdef __cplusplus
}
#endif

#endif
