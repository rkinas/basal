#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BASAL_EDGE_ABI 1
#if defined(_WIN32) && defined(basal_edge_EXPORTS)
#define BASAL_EDGE_API __declspec(dllexport)
#else
#define BASAL_EDGE_API
#endif

typedef struct basal_edge_model basal_edge_model;
typedef struct {
    const char *device;        /* cpu, metal, cuda, vulkan or auto */
    int n_threads;             /* 0 selects physical cores, up to 8 for GPU table gathers */
    int64_t gpu_budget_mb;     /* MiB, 0 for available device memory */
    int host_tables;           /* 1 requests host tables, also the default */
    int max_batch_tokens;      /* 0 defaults to 4096 */
} basal_edge_params;

BASAL_EDGE_API int basal_edge_abi_version(void);
BASAL_EDGE_API basal_edge_model *basal_edge_load(const char *gguf_path, const basal_edge_params *p, char *err,
                                                size_t err_len);
BASAL_EDGE_API int basal_edge_info(const basal_edge_model *m, int *hidden, int *n_layers, int *vocab,
                                   char *desc, size_t desc_len);

/* The caller serializes model access. Pack n prompts end to end, without padding.
 * two_way[i] enables bidirectional global attention for prompt i (max 4096
 * tokens, causal max 8192, total bounded by max_batch_tokens). On success
 * return 0 and write n * hidden fp32 values at the prompts' final positions. */
BASAL_EDGE_API int basal_edge_forward(basal_edge_model *m, const int32_t *tokens, const int32_t *lens,
                                      const uint8_t *two_way, int n, float *out, char *err, size_t err_len);
/* Unscaled option-code weights, n * hidden fp32 values. */
BASAL_EDGE_API int basal_edge_head_rows(basal_edge_model *m, const int32_t *ids, int n, float *out);
BASAL_EDGE_API void basal_edge_free(basal_edge_model *m);

#ifdef __cplusplus
}
#endif
