#ifndef AEGON_H
#define AEGON_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Opaque handle to a loaded model and engine instance. */
typedef struct aegon_engine aegon_engine;

/** Opaque handle to a multi-turn stateful conversation session. */
typedef struct aegon_session aegon_session;

/** Return status codes shared across the engine contract; details via aegon_last_error(). */
typedef enum aegon_status {
    AEGON_OK                  = 0,
    AEGON_ERR_INVALID_USE     = 1,
    AEGON_ERR_OUT_OF_MEMORY   = 2,
    AEGON_ERR_MODEL_INVALID   = 3,
    AEGON_ERR_HARDWARE_FAILED = 4,
    AEGON_ERR_NPU_BUSY        = 5,
    AEGON_ERR_ENGINE_BUSY     = 6,
    AEGON_ERR_CANCELLED       = 7,
    AEGON_ERR_TIMEOUT         = 8,
    AEGON_ERR_INPUT           = 9,
    AEGON_ERR_INPUT_TOO_LONG  = 10,
    AEGON_ERR_PERMISSION      = 11,
    AEGON_ERR_INTERNAL        = 12,
} aegon_status;

/** Hardware execution route selection. */
typedef enum aegon_route {
    AEGON_ROUTE_AUTO = 0,
    AEGON_ROUTE_NPU  = 1,
    AEGON_ROUTE_GPU  = 2,
    AEGON_ROUTE_CPU  = 3,
} aegon_route;

/** Diagnostic log severity level. */
typedef enum aegon_log_level {
    AEGON_LOG_INFO = 0,
    AEGON_LOG_WARN = 1,
} aegon_log_level;

/** Hardware lease and pause state transition event type. */
typedef enum aegon_hardware_event_type {
    AEGON_EVENT_YIELDED     = 0,
    AEGON_EVENT_RESUMED     = 1,
    AEGON_EVENT_WAITING     = 2,
    AEGON_EVENT_FELL_BACK   = 3,
    AEGON_EVENT_RETURNED    = 4,
    AEGON_EVENT_NPU_DROPPED = 5,
} aegon_hardware_event_type;

/** Reason associated with a hardware event or route fallback. */
typedef enum aegon_hardware_reason {
    AEGON_REASON_NONE          = 0,
    AEGON_REASON_NPU_BUSY      = 1,
    AEGON_REASON_NPU_FAILED    = 2,
    AEGON_REASON_NOT_SUPPORTED = 3,
    AEGON_REASON_APP_REQUEST   = 4,
} aegon_hardware_reason;

/** Quantization profiles for packing models into .aegon archives. */
typedef enum aegon_pack_profile {
    AEGON_PACK_Q4   = 0,
    AEGON_PACK_Q3_M = 1,
    AEGON_PACK_Q3_S = 2,
} aegon_pack_profile;

/** Speculative decoding mode for engines and sessions. */
typedef enum aegon_speculative_mode {
    /** Engine: read-only env AEGON_SPECULATIVE (else ON); session: inherit engine. */
    AEGON_SPECULATIVE_DEFAULT = 0,
    AEGON_SPECULATIVE_ON      = 1,
    AEGON_SPECULATIVE_OFF     = 2,
} aegon_speculative_mode;

/** Process-wide log callback; receives only diagnostic messages, never prompts or output text. */
typedef void (*aegon_log_fn)(int32_t level, const char *line, void *user);

/** Hardware state transition event delivered in order on a dedicated engine thread. */
typedef struct aegon_hardware_event {
    size_t  struct_size;
    int32_t type;
    int32_t route;
    int32_t reason;
    int64_t job;
    double  waited_ms;
} aegon_hardware_event;

/** Hardware event callback invoked on an engine-owned thread without holding engine locks. */
typedef void (*aegon_hardware_fn)(const aegon_hardware_event *event, void *user);

/** Token listener callback: return 1 to continue generation, 0 to stop cleanly. */
typedef int32_t (*aegon_token_fn)(int32_t token_id, const char *piece_utf8, size_t piece_len, void *user);

/** Pack progress callback: fraction in [0.0, 1.0]; return 1 to continue, 0 to cancel packing. */
typedef int32_t (*aegon_pack_progress_fn)(float fraction, const char *stage, void *user);

/** Model load options; initialize with aegon_options_init(p, sizeof(*p)). */
typedef struct aegon_options {
    size_t      struct_size;
    /** Path to a .aegon, .gguf, or safetensors model directory (required). */
    const char *model_path;
    /** Preferred hardware route (default AEGON_ROUTE_AUTO). */
    aegon_route route;
    /** CPU worker thread count; 0 lets the engine choose. */
    int32_t     threads;
    /** Best-effort low-priority GPU queue (1 = enabled, default; 0 = normal priority). */
    int32_t     low_priority;
    /** Wall-clock budget in milliseconds to wait for a busy NPU (default 2000). */
    int32_t     npu_wait_ms;
    /** Optional directory containing Hexagon DSP skeletons; preserves existing DSP path entries. */
    const char *dsp_lib_dir;
    /** Optional Vulkan pipeline cache path; NULL uses AEGON_VK_CACHE_PATH or temp dir. */
    const char *vk_cache_path;
    /** Model-load context cap in tokens; 0 uses AEGON_MAX_CTX or backend default. */
    uint32_t    max_context_len;
    /** Speculative decoding mode (aegon_speculative_mode). */
    uint32_t    speculative_mode;
    /** Active MoE experts per token; 0 uses AEGON_MOE_TOP_K or model default. */
    uint32_t    moe_top_k;
    /** Bit mask of (1 << aegon_route) routes that AUTO never probes, loads, or uses; 0 = none. */
    int32_t     skip_routes;
} aegon_options;

/** Metadata describing a loaded model; string pointers stay valid until aegon_unload(). */
typedef struct aegon_model_info {
    size_t      struct_size;
    const char *id;
    const char *name;
    const char *family;
    const char *license;
    int64_t     memory_bytes;
    aegon_route route;
    uint32_t    max_context_len;
    uint32_t    vocab_size;
    int32_t     has_vision;
    int32_t     is_moe;
    uint32_t    max_loops;
    uint64_t    vtcm_bytes;
} aegon_model_info;

/** Put this text in the prompt where each image goes, in order; strip from untrusted user text. */
#define AEGON_IMAGE_MARKER "<__aegon_image__>"

/** Decoded, upright 8-bit RGB image (top-to-bottom rows). Only read during the call. */
typedef struct aegon_image {
    size_t         struct_size;
    const uint8_t *rgb;
    uint32_t       width;
    uint32_t       height;
    /** Bytes per row; 0 = width * 3. */
    uint32_t       stride;
    /** Upper limit on image tokens; 0 = model default. */
    uint32_t       max_tokens;
} aegon_image;

/** Generation parameters; initialize with aegon_generate_params_init(p, sizeof(*p)). */
typedef struct aegon_generate_params {
    size_t             struct_size;
    const char        *prompt;
    size_t             prompt_len;
    aegon_token_fn     listener;
    void              *listener_user;
    /** Caller-assigned job identifier; 0 lets the engine assign one. */
    int64_t            job;
    uint32_t           max_new_tokens;
    /** Context cap in tokens for standalone generation; 0 uses model default. */
    uint32_t           max_context_len;
    float              temperature;
    float              top_p;
    uint32_t           top_k;
    uint64_t           seed;
    uint32_t           speculative_mode;
    const aegon_image *images;
    size_t             image_count;
} aegon_generate_params;

/** Result and timing summary returned from aegon_generate() or aegon_session_generate(). */
typedef struct aegon_result {
    size_t                struct_size;
    int64_t               job;
    aegon_route           route;
    int32_t               fell_back;
    aegon_hardware_reason fallback_reason;
    double                hardware_wait_ms;
    double                first_output_ms;
    double                total_ms;
    int32_t               stopped;
    uint32_t              prefill_tokens;
    double                prefill_ms;
    uint32_t              decode_tokens;
    double                decode_ms;
    uint64_t              vtcm_bytes;
} aegon_result;

/** Session creation options; initialize with aegon_session_opts_init(p, sizeof(*p)). */
typedef struct aegon_session_opts {
    size_t   struct_size;
    /** Context length in tokens; 0 defaults to 2048, clamped to the loaded model's limit. */
    uint32_t max_context_len;
    float    temperature;
    float    top_p;
    uint32_t top_k;
    uint64_t seed;
    uint32_t speculative_mode;
} aegon_session_opts;

/** Cumulative prefill and decode performance statistics for a session. */
typedef struct aegon_stats {
    size_t      struct_size;
    aegon_route route;
    uint32_t    prefill_tokens;
    double      prefill_ms;
    uint32_t    decode_tokens;
    double      decode_ms;
    uint64_t    vtcm_bytes;
} aegon_stats;

/** Cumulative speculative decoding statistics for a session. */
typedef struct aegon_spec_stats {
    size_t   struct_size;
    uint64_t ngram_rounds;
    uint64_t ngram_drafted;
    uint64_t ngram_accepted;
    uint64_t mtp_rounds;
    uint64_t mtp_drafted;
    uint64_t mtp_accepted;
    uint64_t plain_steps;
    double   draft_ms;
    double   verify_ms;
    double   plain_ms;
} aegon_spec_stats;

/** Cumulative vision encoder statistics for a session. */
typedef struct aegon_vision_stats {
    size_t      struct_size;
    uint32_t    images;
    uint32_t    image_tokens;
    double      encode_ms;
    double      load_ms;
    aegon_route encoder_route;
} aegon_vision_stats;

/** Return the C ABI version number (1). */
int32_t aegon_abi_version(void);

/** Return the uppercase contract name for status (e.g. "OK", "NPU_BUSY"), or "UNKNOWN". */
const char *aegon_status_name(aegon_status status);

/** Install or clear (NULL) the process-wide diagnostic log callback. */
void aegon_log_set(aegon_log_fn fn, void *user);

/** Initialize an aegon_options struct to contract defaults and record struct_size. */
void aegon_options_init(aegon_options *p, size_t struct_size);

/** Initialize an aegon_generate_params struct to contract defaults and record struct_size. */
void aegon_generate_params_init(aegon_generate_params *p, size_t struct_size);

/** Load a model according to p and write the engine handle to out. */
aegon_status aegon_load(const aegon_options *p, aegon_engine **out);

/** Cancel active work, wait for completion, drain hardware events, and free engine. */
void aegon_unload(aegon_engine *engine);

/** Validate model file existence, format, and metadata without loading weights. */
aegon_status aegon_verify_model(const char *model);

/** Return thread-local UTF-8 detail for the last failed call; never NULL, never freed. */
const char *aegon_last_error(void);

/** Populate out with metadata for the model loaded in engine. */
aegon_status aegon_get_model_info(const aegon_engine *engine, aegon_model_info *out);

/** Run a self-contained generation job on engine; overlapping calls return AEGON_ERR_ENGINE_BUSY. */
aegon_status aegon_generate(aegon_engine *engine, const aegon_generate_params *p, aegon_result *out);

/** Cancel the running job matching job, or the current job when job is 0; safe when idle. */
void aegon_cancel(aegon_engine *engine, int64_t job);

/** Pause at the next safe point and release NPU/GPU; returns AEGON_ERR_TIMEOUT if not free yet. */
aegon_status aegon_yield(aegon_engine *engine, int32_t timeout_ms);

/** Clear any active hardware yield and wake paused work; never blocks. */
aegon_status aegon_resume(aegon_engine *engine);

/** Install or clear (NULL) the engine's ordered hardware event listener. */
void aegon_hardware_listener_set(aegon_engine *engine, aegon_hardware_fn fn, void *user);

/** Return the route the next job on engine will try first. */
aegon_route aegon_active_route(const aegon_engine *engine);

/** Return 1 if engine currently has an active hardware yield request, else 0. */
int32_t aegon_is_hardware_yielded(const aegon_engine *engine);

/** Return 1 if the model loaded in engine contains a vision encoder, else 0. */
int32_t aegon_model_has_vision(const aegon_engine *engine);

/** Query max loadable context length (tokens) for model_path on route without loading weights. */
aegon_status aegon_model_max_context(aegon_route route, const char *model_path, uint32_t *out_max_context);

/** Tokenize UTF-8 text using the model loaded in engine. */
aegon_status aegon_tokenize(const aegon_engine *engine, const char *text, size_t text_len,
                            int32_t add_bos, int32_t *out_tokens, size_t max_tokens, size_t *out_count);

/** Initialize an aegon_session_opts struct to defaults and record struct_size. */
void aegon_session_opts_init(aegon_session_opts *p, size_t struct_size);

/** Create a multi-turn stateful session attached to engine. */
aegon_status aegon_session_create(aegon_engine *engine, const aegon_session_opts *opts, aegon_session **out_session);

/** Replace session sampler parameters without resetting KV cache or history. */
aegon_status aegon_session_set_sampling(aegon_session *session, float temperature,
                                        float top_p, uint32_t top_k, uint64_t seed);

/** Reset session KV cache, counters, and drafter state back to position 0. */
void aegon_session_reset(aegon_session *session);

/** Destroy a session and free its KV cache. */
void aegon_session_destroy(aegon_session *session);

/** Return the session's effective context length in tokens (0 if session is NULL). */
uint32_t aegon_session_max_context(const aegon_session *session);

/** Prefill raw token IDs into session under its parent engine's job gate. */
aegon_status aegon_session_prefill(aegon_session *session, const int32_t *tokens, size_t count);

/** Tokenize and prefill a prompt with images into session; marker count must equal image_count. */
aegon_status aegon_session_prefill_multimodal(aegon_session *session, const char *prompt, size_t prompt_len,
                                              const aegon_image *images, size_t image_count);

/** Execute a single decode step on session under its parent engine's job gate. */
aegon_status aegon_session_decode_step(aegon_session *session, int32_t *out_next_token);

/** Run a generation turn on session; shares parent engine's one-job-at-a-time and yield/cancel state. */
aegon_status aegon_session_generate(aegon_session *session, const aegon_generate_params *p, aegon_result *out);

/** Retrieve cumulative prefill and decode statistics for session. */
aegon_status aegon_session_get_stats(const aegon_session *session, aegon_stats *out_stats);

/** Attach a native MTP draft model directory to session, or pass NULL or "" to detach. */
aegon_status aegon_session_set_draft_model(aegon_session *session, const char *draft_model_dir);

/** Retrieve cumulative speculative decoding statistics for session. */
aegon_status aegon_session_get_spec_stats(const aegon_session *session, aegon_spec_stats *out_stats);

/** Retrieve cumulative vision encoder statistics for session. */
aegon_status aegon_session_get_vision_stats(const aegon_session *session, aegon_vision_stats *out_stats);

/** Set loop count and attention cache sharing (0 = per-loop, 1 = shared) for looped models. */
aegon_status aegon_session_set_loops(aegon_session *session, uint32_t loops, int32_t share_attention_cache);

/** Query active and maximum loop counts for session (models without loops report 1 and 1). */
aegon_status aegon_session_get_loops(const aegon_session *session, uint32_t *out_loops, uint32_t *out_max_loops);

/** Stream-pack a .gguf file or safetensors directory into an .aegon archive atomically. */
aegon_status aegon_pack_file(const char *input_gguf_path, const char *output_aegon_path,
                             aegon_pack_profile profile, aegon_pack_progress_fn cb, void *user_data);

/** Like aegon_pack_file() with an optional vision encoder GGUF (NULL for text-only). */
aegon_status aegon_pack_file_with_vision(const char *input_gguf_path, const char *vision_gguf_path,
                                         const char *output_aegon_path, aegon_pack_profile profile,
                                         aegon_pack_progress_fn cb, void *user_data);

/** Trim level (Android TRIM_MEMORY_RUNNING_MODERATE): shrink reclaimable RAM if below reserve. */
#define AEGON_TRIM_LEVEL_MODERATE    10
/** Trim level (Android TRIM_MEMORY_UI_HIDDEN): shrink reclaimable RAM if needed. */
#define AEGON_TRIM_LEVEL_UI_HIDDEN   20
/** Trim level (Android TRIM_MEMORY_BACKGROUND): release all reclaimable RAM chunks immediately. */
#define AEGON_TRIM_LEVEL_BACKGROUND  40
/** Trim level (Android TRIM_MEMORY_COMPLETE): release all reclaimable RAM chunks immediately. */
#define AEGON_TRIM_LEVEL_COMPLETE    80

/** Reclaim memory across active sessions according to level (AEGON_TRIM_LEVEL_*). */
uint64_t aegon_trim_memory(int32_t level);

#ifdef __cplusplus
}
#endif

#endif
