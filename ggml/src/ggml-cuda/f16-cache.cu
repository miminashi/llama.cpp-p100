#include "f16-cache.cuh"
#include "common-context.cuh"
#include "convert.cuh"
#include "ggml-backend.h"

#include <map>
#include <mutex>

struct ggml_cuda_f16_cache {
    struct entry {
        ggml_type type;
        int64_t   ne0;
        int64_t   ne1;
        size_t    nbytes;
        half    * data;
    };

    std::mutex mutex;
    std::map<uintptr_t, entry> entries; // by the address of the quantized data
    size_t used = 0;
};

static ggml_cuda_f16_cache g_f16_cache[GGML_CUDA_MAX_DEVICES];

static size_t ggml_cuda_f16_cache_limit() {
    static const size_t limit = [] {
        const char * env = getenv("GGML_CUDA_F16_CACHE_MB");
        return env ? (size_t) std::max(0, atoi(env)) << 20 : (size_t) 0;
    }();
    return limit;
}

static __global__ void ggml_cuda_transpose_f16(const half * src, half * dst, const int ne0, const int ne1) {
    const int i1 = blockIdx.x;
    for (int i0 = threadIdx.x; i0 < ne0; i0 += blockDim.x) {
        dst[(int64_t) i0 * ne1 + i1] = src[(int64_t) i1 * ne0 + i0];
    }
}

// the stream of the backend can be in capture mode, so this uses the stream of the thread
static bool ggml_cuda_f16_cache_fill(const uintptr_t src, const ggml_cuda_f16_cache::entry & e) {
    half * tmp = nullptr;
    if (cudaMalloc(&tmp, e.ne0 * e.ne1 * sizeof(half)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    ggml_get_to_fp16_cuda(e.type)((const void *) src, tmp, e.ne0 * e.ne1, cudaStreamPerThread);
    ggml_cuda_transpose_f16<<<(int) e.ne1, 256, 0, cudaStreamPerThread>>>(tmp, e.data, (int) e.ne0, (int) e.ne1);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    CUDA_CHECK(cudaFree(tmp));
    return true;
}

const half * ggml_cuda_f16_cache_get(const int device, const ggml_tensor * src0) {
    const size_t limit = ggml_cuda_f16_cache_limit();
    if (limit == 0 || ggml_cuda_info().devices[device].cc != GGML_CUDA_CC_PASCAL) {
        return nullptr;
    }
    // test-backend-ops has no weight buffers
    static const bool any_buffer = getenv("GGML_CUDA_F16_CACHE_ANY") != nullptr;
    ggml_backend_buffer_t buffer = src0->view_src ? src0->view_src->buffer : src0->buffer;
    if (!ggml_is_quantized(src0->type) || src0->op != GGML_OP_NONE || !ggml_is_contiguous(src0) || src0->ne[2] != 1 || src0->ne[3] != 1 ||
            buffer == nullptr || (!any_buffer && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) ||
            ggml_get_to_fp16_cuda(src0->type) == nullptr) {
        return nullptr;
    }

    auto & cache = g_f16_cache[device];
    std::lock_guard<std::mutex> lock(cache.mutex);

    const uintptr_t key = (uintptr_t) src0->data;
    const auto it = cache.entries.find(key);
    if (it != cache.entries.end()) {
        const auto & e = it->second;
        return e.type == src0->type && e.ne0 == src0->ne[0] && e.ne1 == src0->ne[1] ? e.data : nullptr;
    }

    const size_t size = ggml_nelements(src0) * sizeof(half);
    if (cache.used + size > limit) {
        return nullptr;
    }
    ggml_cuda_f16_cache::entry e = { src0->type, src0->ne[0], src0->ne[1], ggml_nbytes(src0), nullptr };
    if (cudaMalloc(&e.data, size) != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("%s: device %d has no memory left after %zu MiB\n", __func__, device, cache.used >> 20);
        cache.used = limit;
        return nullptr;
    }
    if (!ggml_cuda_f16_cache_fill(key, e)) {
        CUDA_CHECK(cudaFree(e.data));
        cache.used = limit;
        return nullptr;
    }
    cache.used += size;
    cache.entries.emplace(key, e);
    return e.data;
}

template <typename F>
static void ggml_cuda_f16_cache_for_range(ggml_cuda_f16_cache & cache, const void * ptr, const size_t size, F && f) {
    const uintptr_t p0 = (uintptr_t) ptr;
    const uintptr_t p1 = p0 + size;
    auto it = cache.entries.lower_bound(p0);
    // entries do not overlap, so only the previous one can reach into the range
    if (it != cache.entries.begin()) {
        --it;
    }
    while (it != cache.entries.end() && it->first < p1) {
        if (it->first + it->second.nbytes > p0) {
            it = f(it);
        } else {
            ++it;
        }
    }
}

bool ggml_cuda_f16_cache_has(const int device, const void * ptr, const size_t size) {
    if (ggml_cuda_f16_cache_limit() == 0) {
        return false;
    }
    auto & cache = g_f16_cache[device];
    std::lock_guard<std::mutex> lock(cache.mutex);
    bool res = false;
    ggml_cuda_f16_cache_for_range(cache, ptr, size, [&](auto it) {
        res = true;
        return std::next(it);
    });
    return res;
}

void ggml_cuda_f16_cache_written(const int device, const void * ptr, const size_t size, cudaStream_t stream) {
    if (ggml_cuda_f16_cache_limit() == 0) {
        return;
    }
    auto & cache = g_f16_cache[device];
    std::lock_guard<std::mutex> lock(cache.mutex);
    bool synced = false;
    ggml_cuda_f16_cache_for_range(cache, ptr, size, [&](auto it) {
        ggml_cuda_set_device(device);
        if (!synced) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            synced = true;
        }
        // recorded CUDA graphs use the copy, so it must stay valid
        GGML_ASSERT(ggml_cuda_f16_cache_fill(it->first, it->second) && "no memory to update the fp16 copy of a weight");
        return std::next(it);
    });
}

void ggml_cuda_f16_cache_free(const int device, const void * ptr, const size_t size) {
    if (ggml_cuda_f16_cache_limit() == 0) {
        return;
    }
    auto & cache = g_f16_cache[device];
    std::lock_guard<std::mutex> lock(cache.mutex);
    ggml_cuda_f16_cache_for_range(cache, ptr, size, [&](auto it) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(it->second.data));
        const size_t n = it->second.ne0 * it->second.ne1 * sizeof(half);
        cache.used -= std::min(cache.used, n);
        return cache.entries.erase(it);
    });
}
