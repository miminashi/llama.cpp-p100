#pragma once
#include "common-context.cuh"

// Batched MUL_MAT_ID of Q4_K / Q5_K experts for GPUs without __dp4a: one launch for all experts and no host synchronization.
bool ggml_cuda_mul_mat_id_nodp4a_ok(const ggml_tensor * dst, int cc);
void ggml_cuda_mul_mat_id_nodp4a(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// up, gate, SWIGLU, down and the weighted sum over the used experts, computed on the rows sorted by expert
bool ggml_cuda_moe_nodp4a_ok(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const ggml_tensor * down,
                             const ggml_tensor * weights, const ggml_tensor * dst, int cc);
void ggml_cuda_moe_nodp4a(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
                          const ggml_tensor * down, const ggml_tensor * weights, ggml_tensor * dst);
