#pragma once
#include "common.cuh"

// Device copies of quantized weight matrices as transposed fp16 for the cuBLAS GEMM of large batches.
// GP100 only: a GEMM with a transposed A is slower there, and the copy also saves the conversion in every call.
// GGML_CUDA_F16_CACHE_MB sets the limit per device, 0 (default) turns it off.

// returns src0 as fp16 with ne[1] as the fast dimension, or nullptr. The first call of a tensor makes the copy and waits for it.
const half * ggml_cuda_f16_cache_get(int device, const ggml_tensor * src0);

// returns true if a copy of data in [ptr, ptr + size) exists
bool ggml_cuda_f16_cache_has(int device, const void * ptr, size_t size);

// call after a write to [ptr, ptr + size) was submitted to the stream: waits and updates the copies in place
void ggml_cuda_f16_cache_written(int device, const void * ptr, size_t size, cudaStream_t stream);

// call before the memory [ptr, ptr + size) is freed
void ggml_cuda_f16_cache_free(int device, const void * ptr, size_t size);
