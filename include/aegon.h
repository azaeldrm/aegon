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

typedef struct aegon_engine_opts {
    aegon_backend_t backend;
    uint32_t num_threads;      /* 0 = auto */
    const char *dsp_lib_dir;   /* directory containing libaegon_dsp_skel.so (optional) */
} aegon_engine_opts_t;

typedef struct aegon_session_opts {
    uint32_t max_context_len;  /* 0 = default (4096) */
    float temperature;         /* 0.0 = greedy */
    float top_p;               /* e.g. 0.95 */
    uint32_t top_k;            /* e.g. 64, 0 = disabled */
    uint64_t seed;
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

aegon_status_t aegon_session_create(aegon_model_t *model, const aegon_session_opts_t *opts, aegon_session_t **out_session);
void aegon_session_reset(aegon_session_t *session);
void aegon_session_destroy(aegon_session_t *session);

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

#ifdef __cplusplus
}
#endif

#endif /* AEGON_H */
