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
} aegon_status_t;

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

#ifdef __cplusplus
}
#endif

#endif /* AEGON_H */
