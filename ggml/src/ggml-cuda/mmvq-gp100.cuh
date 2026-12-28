#pragma once

#include "common-context.cuh"
#include "mm.cuh"

// GP100 (sm_60) fp16 matrix-vector path for quantized matmuls with few columns, see mmvq-gp100.cu
// fusion: nullptr, or a plain gate/up/SWIGLU fusion (src0 = ffn_up, fusion->gate = ffn_gate, dst = the GLU output)
bool ggml_cuda_gp100_mmvq_supported(int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                                    const ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion);

void ggml_cuda_gp100_mmvq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                          const ggml_cuda_mm_fusion_args_host * fusion);

// up, gate, SWIGLU, down and the weighted sum of the routed experts of up to MMVQ_MAX_BATCH_SIZE tokens, see ggml_cuda_moe_nodp4a_ok
void ggml_cuda_gp100_moe(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * down,
                         const ggml_tensor * weights, float * dst, bool replica);

// RMS_NORM + MUL, keeps the fp16 activations for the matmuls that read src1 (mul or a view of all of it); false if not supported
bool ggml_cuda_gp100_rms_norm_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * rms_norm, ggml_tensor * mul, const ggml_tensor * src1);

// F32 or BF16 matrix-vector products with up to MMVQ_MAX_BATCH_SIZE columns; false if not supported
bool ggml_cuda_gp100_mmv_fp(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);
