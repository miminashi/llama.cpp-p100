// Copied from https://github.com/qr0n/p100-llama-cpp (ggml/src/ggml-cuda/mmvq-gp100.cu) with changes, under this license:
//
// MIT License
//
// Copyright (c) 2026 qr0n
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// GP100 (sm_60) fp16 matrix-vector path at batch size 1 (Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0, IQ4_NL).
//
// sm_60 has no __dp4a: the generic MMVQ emulates every int8 dot with four scalar multiplies and is
// instruction-issue bound at ~45% of HBM2 bandwidth. GP100 does have full-rate half2 FMA, so here:
//   - activations are converted once to fp16, pre-scaled per 32-block by a power of two so that
//     max|y| < 2^15 (no overflow possible), with the exact fp32 block sum kept for the min term;
//   - weights are unpacked with byte permutes straight into SUBNORMAL half bit patterns, i.e. the
//     value q * 2^-24, which is exact and needs no magic-number subtraction; HFMA2 on sm_60 handles
//     subnormal operands at full rate;
//   - products accumulate in fp16 over one sub-block (16 terms per lane, bounded below 1.0), then
//     are flushed to fp32 with the sub-block scale.
// The result is ~10x closer to an fp64 reference than the q8_1 path it replaces (activation
// quantization to 8 bits dominates that path's error).
//
// Device code is compiled for sm_60 only, so every other architecture's SASS is unchanged.

#include "mmvq-gp100.cuh"
#include "mmvq.cuh"
#include "common-arch.cuh"
#include "unary.cuh"

#include <algorithm>
#include <cstdio>
#include <vector>


// Raw PRMT, default mode: selector bit 3 means sign-replicate. __byte_perm promises to ignore that bit,
// so the compiler masks every selector with 0x7777; the IQ4_XS lookup below never needs the mask.
static __device__ __forceinline__ uint32_t gp100_prmt(const uint32_t a, const uint32_t b, const uint32_t c) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

static __device__ __forceinline__ float gp100_byte_f(const uint32_t w, const int sel) {
    // byte `sel` of w -> float, exact: place it in the mantissa of 2^23 and subtract 2^23
    return __int_as_float(__byte_perm(w, 0x4B000000u, 0x7650 | sel)) - 8388608.f;
}

// x (f32, K) -> y (f16, K) with y = x * 2^k per 32-block, max|y| < 2^15;
// ys[b] = {2^(24-k), sum of the block's x}: 2^24 undoes the subnormal weight encoding;
// s16[2b + h] = sum of the block's 16-element half h (Q6_K sub-blocks are 16 wide).
static __global__ void gp100_prep_act(const float * __restrict__ x, half * __restrict__ y, float2 * __restrict__ ys,
                                      float * __restrict__ s16, const int nblocks, const int nb32 = 1 << 30, const int64_t stride_col = 0) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    const int b = blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE;
    const int l = threadIdx.x % WARP_SIZE;
    if (b >= nblocks) {
        return;
    }
    // column b / nb32 of src1 (stride_col floats apart), written contiguously: y is [ncols][K]
    const float v = x[(int64_t) (b / nb32) * stride_col + (b % nb32) * 32 + l];
    float a = fabsf(v);
    float s = v;
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, o));
        s += __shfl_xor_sync(0xFFFFFFFF, s, o);
    }
    if (l % 16 == 0) {
        s16[2 * b + l / 16] = s;
    }
    a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, 16));
    s += __shfl_xor_sync(0xFFFFFFFF, s, 16);
    int e = 0;
    if (a > 0.0f) {
        frexpf(a, &e); // a in [2^(e-1), 2^e)
    }
    const int k = 15 - e;
    y[b * 32 + l] = __float2half_rn(ldexpf(v, k));
    if (l == 0) {
        ys[b] = make_float2(ldexpf(1.0f, 24 - k), s);
    }
#else
    GGML_UNUSED_VARS(x, y, ys, s16, nblocks, nb32, stride_col);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Warp-reduce the RT row sums and store. With GLU the kernel ran rows [0,R) of ffn_up and [R,2R) of ffn_gate
// for the same outputs, and stores swiglu = silu(gate) * up (same formula as the unfused GLU op).
template <int R, bool GLU>
static __device__ __forceinline__ void gp100_store(float * sum, float * __restrict__ dst, const int row0, const int nrows, const int lane) {
    constexpr int RT = GLU ? 2*R : R;
#pragma unroll
    for (int r = 0; r < RT; r++) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum[r] += __shfl_xor_sync(0xFFFFFFFF, sum[r], o);
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        if (lane == 0 && row0 + r < nrows) {
            dst[row0 + r] = GLU ? ggml_cuda_op_silu_single(sum[R + r]) * sum[r] : sum[r];
        }
    }
}

// Same, but the block's four warps each summed a different slice of K, so their sums are combined through
// shared memory before the store. For short matrices one warp per row over the whole K is a latency chain:
// a 24-row ssm_alpha at K=5120 walks 160 weight blocks serially, and the generic kernel beat us there.
template <int R, bool GLU>
static __device__ __forceinline__ void gp100_store_ksplit(float * sum, float * __restrict__ dst, const int row0,
                                                          const int nrows, const int lane, const int warp) {
    constexpr int RT = GLU ? 2*R : R;
    __shared__ float red[4][RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum[r] += __shfl_xor_sync(0xFFFFFFFF, sum[r], o);
        }
        if (lane == 0) {
            red[warp][r] = sum[r];
        }
    }
    __syncthreads();
    if (warp != 0) {
        return;
    }
#pragma unroll
    for (int r = 0; r < RT; r++) {
        sum[r] = red[0][r] + red[1][r] + red[2][r] + red[3][r];
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        if (lane == 0 && row0 + r < nrows) {
            dst[row0 + r] = GLU ? ggml_cuda_op_silu_single(sum[R + r]) * sum[r] : sum[r];
        }
    }
}

// One warp computes R rows. Within a warp, 4 groups of 8 threads each take one super-block per
// iteration; thread t of a group owns sub-blocks 2*(t/2) and 2*(t/2)+1, positions 16*(t%2)..+15.
// Q4_K and Q5_K share the super-block header (d, dmin, 12 bytes of 6-bit scales/mins) and the low-nibble
// layout; Q5_K adds 32 bytes of high bits between the header and the nibbles.
template <ggml_type type> struct gp100_kq;
template <> struct gp100_kq<GGML_TYPE_Q4_K> { typedef block_q4_K block; static constexpr int qs_u4 = 1; static constexpr bool has_qh = false; };
template <> struct gp100_kq<GGML_TYPE_Q5_K> { typedef block_q5_K block; static constexpr int qs_u4 = 3; static constexpr bool has_qh = true;  };

template <ggml_type type, int R, bool GLU>
static __device__ __forceinline__ void gp100_mmvq_kq_body(
        const void * __restrict__ vW, const void * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int RT = GLU ? 2*R : R; // with GLU: R rows of ffn_up, then the same R rows of ffn_gate
    GGML_UNUSED(s16);
    typedef typename gp100_kq<type>::block block;
    constexpr int U4_PER_BLOCK = sizeof(block) / sizeof(uint4); // q4_K 9, q5_K 11
    static_assert(sizeof(block) % sizeof(uint4) == 0, "block must be a whole number of uint4");

    const int lane = threadIdx.x % WARP_SIZE;
    const int row0 = (blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE) * R;
    const int g  = lane / 8;
    const int t  = lane % 8;
    const int jj = t / 2;
    const int hf = t % 2;

    const uint4 * base[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        const block * W = (const block *) ((GLU && r >= R) ? vG : vW);
        const int row = min(row0 + r % R, nrows - 1); // clamp: out-of-range rows are computed but not stored
        base[r] = (const uint4 *) (W + (int64_t) row * stride_row + g);
    }

    // per-thread 6-bit scale decode: sub-blocks j<4: sc = A&63, m = B&63;
    // j>=4: sc = (C&0xF)|((A>>6)<<4), m = (C>>4)|((B>>6)<<4)   (A,B,C = scales[0..3], [4..7], [8..11])
    const bool     hi_sc = jj >= 2;
    const uint32_t mA = hi_sc ? 0u : 0x3F3F3F3Fu;
    const uint32_t mC = hi_sc ? 0x0F0F0F0Fu : 0u;
    const uint32_t mS = hi_sc ? 0x30303030u : 0u;
    const uint32_t mH = hf ? 0u : ~0u; // the two halves of a sub-block share its min: add it once
    const int      bsel = 2 * (jj & 1);

    float sum[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        sum[r] = 0.0f;
    }

    for (int sb = g; sb < nsb; sb += 4) {
        uint4 hd[RT], qh[RT], qs[RT];
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint4 * p = base[r] + (sb - g) * U4_PER_BLOCK;
            hd[r] = __ldg(p);                                  // d, dmin, scales[12]
            qh[r] = gp100_kq<type>::has_qh ? __ldg(p + 1 + hf) : make_uint4(0, 0, 0, 0); // q5_K high bits, positions 16*hf..
            qs[r] = __ldg(p + gp100_kq<type>::qs_u4 + t);      // low nibbles of sub-blocks 2jj (lo) and 2jj+1 (hi)
        }
        const uint4 * yp = (const uint4 *) (y + sb * 256 + 64 * jj + 16 * hf);
        const uint4 yv[4] = {__ldg(yp), __ldg(yp + 1), __ldg(yp + 4), __ldg(yp + 5)};
        const float4 sc4 = __ldg((const float4 *) (ys + sb * 8 + 2 * jj)); // {rescale_lo, sum_lo, rescale_hi, sum_hi}
        const half2 * YL = (const half2 *) &yv[0];
        const half2 * YH = (const half2 *) &yv[2];

#pragma unroll
        for (int r = 0; r < RT; r++) {
            half2 al = __float2half2_rn(0.0f);
            half2 ah = al;
            const uint32_t qsw[4] = {qs[r].x, qs[r].y, qs[r].z, qs[r].w};
            const uint32_t qhw[4] = {qh[r].x, qh[r].y, qh[r].z, qh[r].w};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint32_t w   = qsw[k];
                const uint32_t q   = qhw[k] >> (2 * jj);
                uint32_t vlo = w & 0x0F0F0F0Fu;          // one value per byte
                uint32_t vhi = (w >> 4) & 0x0F0F0F0Fu;
                if constexpr (gp100_kq<type>::has_qh) {  // q5_K: 5th bit
                    vlo |= (q & 0x01010101u) << 4;
                    vhi |= (q & 0x02020202u) << 3;
                }
                const uint32_t l0 = __byte_perm(vlo, 0, 0x4140); // bytes 0,1 -> two subnormal halves
                const uint32_t l1 = __byte_perm(vlo, 0, 0x4342); // bytes 2,3
                const uint32_t h0 = __byte_perm(vhi, 0, 0x4140);
                const uint32_t h1 = __byte_perm(vhi, 0, 0x4342);
                al = __hfma2(*(const half2 *) &l0, YL[2*k + 0], al);
                al = __hfma2(*(const half2 *) &l1, YL[2*k + 1], al);
                ah = __hfma2(*(const half2 *) &h0, YH[2*k + 0], ah);
                ah = __hfma2(*(const half2 *) &h1, YH[2*k + 1], ah);
            }
            const uint32_t A = hd[r].y;
            const uint32_t B = hd[r].z;
            const uint32_t C = hd[r].w;
            const uint32_t scw = (A & mA) | ( C       & mC) | ((A >> 2) & mS);
            const uint32_t mw  = ((B & mA) | ((C >> 4) & mC) | ((B >> 2) & mS)) & mH;
            const float2   dm  = __half22float2(*(const half2 *) &hd[r].x);
            const float    sl  = __half2float(__hadd(__low2half(al), __high2half(al)));
            const float    sh  = __half2float(__hadd(__low2half(ah), __high2half(ah)));
            sum[r] += dm.x * fmaf(gp100_byte_f(scw, bsel) * sc4.x, sl, gp100_byte_f(scw, bsel + 1) * sc4.z * sh)
                    - dm.y * fmaf(gp100_byte_f(mw,  bsel),  sc4.y,     gp100_byte_f(mw,  bsel + 1) * sc4.w);
        }
    }

    gp100_store<R, GLU>(sum, dst, row0, nrows, lane);
#else
    GGML_UNUSED_VARS(vW, vG, y, ys, s16, dst, nrows, nsb, stride_row);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

template <ggml_type type, int R, bool GLU>
static __global__ void __launch_bounds__(128) gp100_mmvq_kq(
        const void * __restrict__ vW, const void * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    gp100_mmvq_kq_body<type, R, GLU>(vW, vG, y, ys, s16, dst, nrows, nsb, stride_row);
#else
    GGML_UNUSED_VARS(vW, vG, y, ys, s16, dst, nrows, nsb, stride_row);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Q4_K/Q5_K with 2..8 columns (speculative-decoding verification, small batches). Same weight path as the
// single-column kernel; each unpacked half2 of weights is FMA'd against every column, so the unpack cost -
// the expensive part on GP100 - is paid once per weight, not once per column. Kept separate from gp100_mmvq_kq
// on purpose: that one's load schedule is tuned in situ (see the note there).
template <ggml_type type, int R, int NC>
static __global__ void __launch_bounds__(128) gp100_mmvq_kq_nc(
        const void * __restrict__ vW, const half * __restrict__ y, const float2 * __restrict__ ys,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row, const int stride_dst) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    // v2: R rows stay in flight like the single-column kernel; each row's 32 weights per thread are unpacked
    // ONCE into 16 half2 registers, then every column is FMA'd against them. Column activations are re-read
    // per row through the read-only cache (all rows and warps of a block read the same addresses), so the
    // register cost of a column is 16, not 16 x R.
    typedef typename gp100_kq<type>::block block;
    constexpr int U4 = sizeof(block) / sizeof(uint4);
    const int K = nsb * QK_K;

    const int lane = threadIdx.x % WARP_SIZE;
    const int row0 = (blockIdx.x * 4 + threadIdx.x / WARP_SIZE) * R;
    const int g = lane / 8, t = lane % 8, jj = t / 2, hf = t % 2;

    const uint4 * base[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        base[r] = (const uint4 *) ((const block *) vW + (int64_t) min(row0 + r, nrows - 1) * stride_row + g);
    }
    const bool     hiS = jj >= 2;
    const uint32_t mA = hiS ? 0u : 0x3F3F3F3Fu, mC = hiS ? 0x0F0F0F0Fu : 0u, mS = hiS ? 0x30303030u : 0u;
    const int      bsel = 2 * (jj & 1);
    const uint32_t mH = hf ? 0u : ~0u;

    float sum[R][NC];
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            sum[r][c] = 0.0f;
        }
    }

    for (int sb = g; sb < nsb; sb += 4) {
        uint4 hd[R], qh[R], qs[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint4 * p = base[r] + (sb - g) * U4;
            hd[r] = __ldg(p);
            qh[r] = gp100_kq<type>::has_qh ? __ldg(p + 1 + hf) : make_uint4(0, 0, 0, 0);
            qs[r] = __ldg(p + gp100_kq<type>::qs_u4 + t);
        }
        const int yoff = sb * 256 + 64 * jj + 16 * hf;
        const int soff = sb * 8 + 2 * jj;
#pragma unroll
        for (int r = 0; r < R; r++) {
            uint32_t wl[8], wh[8]; // this row's 32 weights as subnormal half2: lo sub-block, hi sub-block
            const uint32_t qsw[4] = {qs[r].x, qs[r].y, qs[r].z, qs[r].w};
            const uint32_t qhw[4] = {qh[r].x, qh[r].y, qh[r].z, qh[r].w};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint32_t w = qsw[k], q = qhw[k] >> (2 * jj);
                uint32_t vlo = w & 0x0F0F0F0Fu, vhi = (w >> 4) & 0x0F0F0F0Fu;
                if constexpr (gp100_kq<type>::has_qh) {
                    vlo |= (q & 0x01010101u) << 4;
                    vhi |= (q & 0x02020202u) << 3;
                }
                wl[2*k] = __byte_perm(vlo, 0, 0x4140); wl[2*k + 1] = __byte_perm(vlo, 0, 0x4342);
                wh[2*k] = __byte_perm(vhi, 0, 0x4140); wh[2*k + 1] = __byte_perm(vhi, 0, 0x4342);
            }
            const uint32_t A = hd[r].y, B = hd[r].z, C = hd[r].w;
            const uint32_t scw = (A & mA) | (C & mC) | ((A >> 2) & mS);
            const uint32_t mw  = ((B & mA) | ((C >> 4) & mC) | ((B >> 2) & mS)) & mH;
            const float2 dm  = __half22float2(*(const half2 *) &hd[r].x);
            const float  sc0 = dm.x * gp100_byte_f(scw, bsel), sc1 = dm.x * gp100_byte_f(scw, bsel + 1);
            const float  m0  = dm.y * gp100_byte_f(mw,  bsel), m1  = dm.y * gp100_byte_f(mw,  bsel + 1);
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const uint4 * yp = (const uint4 *) (y + (int64_t) c * K + yoff);
                const uint4 y0 = __ldg(yp), y1 = __ldg(yp + 1), y2 = __ldg(yp + 4), y3 = __ldg(yp + 5);
                const float4 s4 = __ldg((const float4 *) (ys + (int64_t) c * (K / 32) + soff));
                const half2 * YL0 = (const half2 *) &y0; const half2 * YL1 = (const half2 *) &y1;
                const half2 * YH0 = (const half2 *) &y2; const half2 * YH1 = (const half2 *) &y3;
                half2 al = __float2half2_rn(0.0f), ah = al;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    al = __hfma2(*(const half2 *) &wl[k],     YL0[k], al);
                    al = __hfma2(*(const half2 *) &wl[4 + k], YL1[k], al);
                    ah = __hfma2(*(const half2 *) &wh[k],     YH0[k], ah);
                    ah = __hfma2(*(const half2 *) &wh[4 + k], YH1[k], ah);
                }
                const float sl = __half2float(__hadd(__low2half(al), __high2half(al)));
                const float sh = __half2float(__hadd(__low2half(ah), __high2half(ah)));
                float acc = sum[r][c];
                acc = fmaf(sc0, sl * s4.x, acc);
                acc = fmaf(sc1, sh * s4.z, acc);
                acc = fmaf(-m0, s4.y, acc);
                sum[r][c] = fmaf(-m1, s4.w, acc);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            float v = sum[r][c];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFF, v, o);
            }
            if (lane == 0 && row0 + r < nrows) {
                dst[(int64_t) c * stride_dst + row0 + r] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, y, ys, dst, nrows, nsb, stride_row, stride_dst);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// IQ4_XS: 8 sub-blocks of 32 with 6-bit scales, values from the 16-entry non-linear kvalues_iq4nl table.
// Thread t of a group owns sub-block t: qs[16t..16t+15], low nibbles = weights 0..15, high = 16..31.
// The table is stored +128 (all entries 1..241, so they fit an unsigned byte and a subnormal half);
// the 128 * sum(x) it adds is removed exactly in fp32 with the prep kernel's block sum.
// A 136-byte block is only 8-byte aligned, so it is loaded as uint2.
template <int R, bool GLU>
static __global__ void __launch_bounds__(128) gp100_mmvq_iq4_xs(
        const void * __restrict__ vW, const void * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int RT = GLU ? 2*R : R; // with GLU: R rows of ffn_up, then the same R rows of ffn_gate
    GGML_UNUSED(s16);
    constexpr int U2_PER_BLOCK = sizeof(block_iq4_xs) / sizeof(uint2); // 17
    static_assert(sizeof(block_iq4_xs) % sizeof(uint2) == 0, "iq4_xs block must be a whole number of uint2");
    // kvalues_iq4nl + 128, little-endian bytes
    constexpr uint32_t T0 = 0x3F2D1801u, T1 = 0x766A5D4Fu, T2 = 0xA6998D81u, T3 = 0xF1D9C5B5u;

    const int lane = threadIdx.x % WARP_SIZE;
    const int row0 = (blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE) * R;
    const int g = lane / 8;
    const int t = lane % 8;

    const uint2 * base[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        const int row = min(row0 + r % R, nrows - 1);
        base[r] = (const uint2 *) ((const block_iq4_xs *) ((GLU && r >= R) ? vG : vW) + (int64_t) row * stride_row + g);
    }

    float sum[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        sum[r] = 0.0f;
    }

    for (int sb = g; sb < nsb; sb += 4) {
        uint2 hd[RT], q0[RT], q1[RT];
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint2 * p = base[r] + (sb - g) * U2_PER_BLOCK;
            hd[r] = __ldg(p);             // d | scales_h << 16, scales_l[4]
            q0[r] = __ldg(p + 1 + 2 * t); // qs[16t .. 16t+7]
            q1[r] = __ldg(p + 2 + 2 * t); // qs[16t+8 .. 16t+15]
        }
        const uint4 * yp = (const uint4 *) (y + sb * 256 + 32 * t);
        const uint4 yv[4] = {__ldg(yp), __ldg(yp + 1), __ldg(yp + 2), __ldg(yp + 3)};
        const float2 sc = __ldg(ys + sb * 8 + t); // {rescale, sum}
        const half2 * YL = (const half2 *) &yv[0]; // weights 0..15 of the sub-block
        const half2 * YH = (const half2 *) &yv[2]; // weights 16..31

#pragma unroll
        for (int r = 0; r < RT; r++) {
            half2 acc = __float2half2_rn(0.0f);
            const uint32_t qw[4] = {q0[r].x, q0[r].y, q1[r].x, q1[r].y};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                // nibbles of qw: [w(4k) lo, w(16+4k) hi, w(4k+1), w(17+4k), w(4k+2), w(18+4k), w(4k+3), w(19+4k)]
                const uint32_t q  = qw[k];
                // low-table lookups use q as is (indices >= 8 come out sign-replicated and are discarded by
                // the select); high-table lookups use q ^ 0x88888888, so bit 3 is clear exactly where needed
                const uint32_t qx = q ^ 0x88888888u;
                const uint32_t S  = ((q >> 1) & 0x44444444u) | 0x32103210u; // pick upper table half where bit 3 is set
                const uint32_t v0 = gp100_prmt(gp100_prmt(T0, T1, q),       gp100_prmt(T2, T3, qx),       S);
                const uint32_t v1 = gp100_prmt(gp100_prmt(T0, T1, q >> 16), gp100_prmt(T2, T3, qx >> 16), S >> 16);
                const uint32_t a = __byte_perm(v0, 0, 0x4240); // w(4k),    w(4k+1)
                const uint32_t b = __byte_perm(v1, 0, 0x4240); // w(4k+2),  w(4k+3)
                const uint32_t c = __byte_perm(v0, 0, 0x4341); // w(16+4k), w(17+4k)
                const uint32_t d = __byte_perm(v1, 0, 0x4341); // w(18+4k), w(19+4k)
                acc = __hfma2(*(const half2 *) &a, YL[2*k + 0], acc);
                acc = __hfma2(*(const half2 *) &b, YL[2*k + 1], acc);
                acc = __hfma2(*(const half2 *) &c, YH[2*k + 0], acc);
                acc = __hfma2(*(const half2 *) &d, YH[2*k + 1], acc);
            }
            const int   ls = ((hd[r].y >> (4 * t)) & 0xF) | (((hd[r].x >> (16 + 2 * t)) & 3) << 4);
            const float dl = __half2float(__ushort_as_half((unsigned short) (hd[r].x & 0xFFFF))) * (float) (ls - 32);
            const float s  = __half2float(__hadd(__low2half(acc), __high2half(acc)));
            sum[r] += dl * fmaf(s, sc.x, -128.0f * sc.y);
        }
    }

    gp100_store<R, GLU>(sum, dst, row0, nrows, lane);
#else
    GGML_UNUSED_VARS(vW, vG, y, ys, s16, dst, nrows, nsb, stride_row);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// IQ4_XS with 2..8 columns: the table lookup is done once per weight word and FMA'd against every column.
template <int R, int NC>
static __global__ void __launch_bounds__(128) gp100_mmvq_iq4_xs_nc(
        const void * __restrict__ vW, const half * __restrict__ y, const float2 * __restrict__ ys,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row, const int stride_dst) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int U2 = sizeof(block_iq4_xs) / sizeof(uint2); // 17
    constexpr uint32_t T0 = 0x3F2D1801u, T1 = 0x766A5D4Fu, T2 = 0xA6998D81u, T3 = 0xF1D9C5B5u;
    const int K = nsb * QK_K;

    const int lane = threadIdx.x % WARP_SIZE;
    const int row0 = (blockIdx.x * 4 + threadIdx.x / WARP_SIZE) * R;
    const int g = lane / 8;
    const int t = lane % 8;

    const uint2 * base[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        base[r] = (const uint2 *) ((const block_iq4_xs *) vW + (int64_t) min(row0 + r, nrows - 1) * stride_row + g);
    }
    float sum[R][NC];
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            sum[r][c] = 0.0f;
        }
    }

    for (int sb = g; sb < nsb; sb += 4) {
        uint2 hd[R], q0[R], q1[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint2 * p = base[r] + (sb - g) * U2;
            hd[r] = __ldg(p);
            q0[r] = __ldg(p + 1 + 2 * t);
            q1[r] = __ldg(p + 2 + 2 * t);
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
            uint32_t wv[16]; // this row's 32 weights (table value + 128) as subnormal half2, in y order
            const uint32_t qw[4] = {q0[r].x, q0[r].y, q1[r].x, q1[r].y};
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint32_t q  = qw[k];
                const uint32_t qx = q ^ 0x88888888u;
                const uint32_t S  = ((q >> 1) & 0x44444444u) | 0x32103210u;
                const uint32_t v0 = gp100_prmt(gp100_prmt(T0, T1, q),       gp100_prmt(T2, T3, qx),       S);
                const uint32_t v1 = gp100_prmt(gp100_prmt(T0, T1, q >> 16), gp100_prmt(T2, T3, qx >> 16), S >> 16);
                wv[2*k]         = __byte_perm(v0, 0, 0x4240); // w(4k),    w(4k+1)
                wv[2*k + 1]     = __byte_perm(v1, 0, 0x4240); // w(4k+2),  w(4k+3)
                wv[8 + 2*k]     = __byte_perm(v0, 0, 0x4341); // w(16+4k), w(17+4k)
                wv[8 + 2*k + 1] = __byte_perm(v1, 0, 0x4341);
            }
            const int   ls = ((hd[r].y >> (4 * t)) & 0xF) | (((hd[r].x >> (16 + 2 * t)) & 3) << 4);
            const float dl = __half2float(__ushort_as_half((unsigned short) (hd[r].x & 0xFFFF))) * (float) (ls - 32);
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const uint4 * yp = (const uint4 *) (y + (int64_t) c * K + sb * 256 + 32 * t);
                const uint4 yv[4] = {__ldg(yp), __ldg(yp + 1), __ldg(yp + 2), __ldg(yp + 3)};
                const float2 sc = __ldg(ys + (int64_t) c * (K / 32) + sb * 8 + t);
                const half2 * Y = (const half2 *) yv;
                half2 acc = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; i++) {
                    acc = __hfma2(*(const half2 *) &wv[i], Y[i], acc);
                }
                const float sv = __half2float(__hadd(__low2half(acc), __high2half(acc)));
                sum[r][c] += dl * fmaf(sv, sc.x, -128.0f * sc.y);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            float v = sum[r][c];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFF, v, o);
            }
            if (lane == 0 && row0 + r < nrows) {
                dst[(int64_t) c * stride_dst + row0 + r] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, y, ys, dst, nrows, nsb, stride_row, stride_dst);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// int8 byte `sel` of w -> float, exact and full rate (no I2F): 2^23 + (b ^ 0x80) - (2^23 + 128)
static __device__ __forceinline__ float gp100_s8_f(const uint32_t w, const int sel) {
    return __int_as_float(__byte_perm(w ^ 0x80808080u, 0x4B000000u, 0x7650 | sel)) - 8388736.f;
}

// Q6_K: 210-byte blocks are only 2-byte aligned, so 32-bit loads straight from global memory are both
// scattered and many (13 per thread per block: 329 GB/s). Instead, a warp's 4 consecutive blocks of a row
// (840 contiguous bytes) are staged with coalesced 16-byte loads into a per-warp shared buffer, and each
// thread reads its 8-byte chunks from there with a funnel shift (8704x5120: 380 GB/s vs 246 generic).
// Thread t of a group owns half n = t/4 and positions l = 8*(t%4)..+7 of all four 32-runs of that half,
// i.e. 8 weights of each of 4 sixteen-wide sub-blocks. q (0..63) is used as a subnormal half; the -32
// offset is removed in fp32 with the per-16 sums, once per sub-block by the even thread of each pair.
template <int R, bool GLU>
static __device__ __forceinline__ void gp100_mmvq_q6_K_body(
        const void * __restrict__ vW, const void * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int RT = GLU ? 2*R : R; // with GLU: R rows of ffn_up, then the same R rows of ffn_gate
    constexpr int STAGE_U4 = 56; // >= (15 + 4*210 + 15) / 16
    __shared__ uint4 stage[4][RT][STAGE_U4];

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int g = lane / 8;
    const int t = lane % 8;
    const int n = t / 4;
    const int c = t % 4;
    const int i0 = c / 2;
    const float offm = (c & 1) ? 0.0f : -32.0f;

    const uint4 * gp[RT];
    int mis[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        const uintptr_t a = (uintptr_t) ((const block_q6_K *) ((GLU && r >= R) ? vG : vW) + (int64_t) min(row0 + r % R, nrows - 1) * stride_row);
        gp[r]  = (const uint4 *) (a & ~(uintptr_t) 15);
        mis[r] = a & 15;
    }

    float sum[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        sum[r] = 0.0f;
    }

    const int nit = (nsb + 3) / 4;
    for (int it = 0; it < nit; it++) {
        const int  sb   = 4 * it + g;
        const bool act  = sb < nsb;
        const int  nblk = min(nsb - 4 * it, 4);

        int m[RT];
        uint4 v0[RT], v1[RT];
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const int off = mis[r] + 840 * it;
            const uint4 * src = gp[r] + (off >> 4);
            m[r] = off & 15;
            const int nu4 = (m[r] + 210 * nblk + 15) >> 4; // only the 16-byte chunks that hold these blocks
            v0[r] = lane      < nu4 ? __ldg(src + lane)      : make_uint4(0, 0, 0, 0);
            v1[r] = lane + 32 < nu4 ? __ldg(src + lane + 32) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < RT; r++) {
            stage[warp][r][lane] = v0[r];
            if (lane + 32 < STAGE_U4) {
                stage[warp][r][lane + 32] = v1[r];
            }
        }
        __syncwarp();

        const uint4 zero4 = make_uint4(0, 0, 0, 0);
        const uint4 * yp = (const uint4 *) (y + sb * 256 + 128 * n + 8 * c);
        const uint4 yv[4] = {act ? __ldg(yp) : zero4, act ? __ldg(yp + 4) : zero4, act ? __ldg(yp + 8) : zero4, act ? __ldg(yp + 12) : zero4};
        const float4 rs01 = act ? __ldg((const float4 *) (ys + sb * 8 + 4 * n))     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 rs23 = act ? __ldg((const float4 *) (ys + sb * 8 + 4 * n + 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float  rs[4] = {rs01.x, rs01.z, rs23.x, rs23.z};
        const float * sp = s16 + sb * 16 + 8 * n + i0;
        const float  so[4] = {act ? __ldg(sp + 0) * offm : 0.0f, act ? __ldg(sp + 2) * offm : 0.0f,
                              act ? __ldg(sp + 4) * offm : 0.0f, act ? __ldg(sp + 6) * offm : 0.0f};

#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint8_t  * bb  = (const uint8_t *) &stage[warp][r][0] + m[r] + 210 * g; // this group's block
            const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
            const uint32_t   shf = ((uintptr_t) bb & 3) * 8;
            auto ld8 = [&](const int byteoff) {
                const uint32_t * q = w + byteoff / 4;
                return make_uint2(__funnelshift_r(q[0], q[1], shf), __funnelshift_r(q[1], q[2], shf));
            };
            const uint2    L0 = ld8(64 * n + 8 * c);
            const uint2    L1 = ld8(64 * n + 32 + 8 * c);
            const uint2    QH = ld8(128 + 32 * n + 8 * c);
            const uint2    SC = ld8(192 + 8 * n);
            const uint32_t DW = __funnelshift_r(w[52], w[53], shf); // d at byte 208

            half2 acc[4];
#pragma unroll
            for (int mm = 0; mm < 4; mm++) {
                acc[mm] = __float2half2_rn(0.0f);
            }
            const uint32_t l0w[2] = {L0.x, L0.y};
            const uint32_t l1w[2] = {L1.x, L1.y};
            const uint32_t hw[2]  = {QH.x, QH.y};
#pragma unroll
            for (int k = 0; k < 2; k++) { // 4 bytes = positions 8c+4k .. +3
                const uint32_t a = l0w[k], b = l1w[k], h = hw[k];
                const uint32_t v[4] = {
                    ( a       & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4),
                    ( b       & 0x0F0F0F0Fu) | ((h & 0x0C0C0C0Cu) << 2),
                    ((a >> 4) & 0x0F0F0F0Fu) | ( h & 0x30303030u),
                    ((b >> 4) & 0x0F0F0F0Fu) | ((h >> 2) & 0x30303030u)};
#pragma unroll
                for (int mm = 0; mm < 4; mm++) {
                    const half2 * Y = (const half2 *) &yv[mm];
                    const uint32_t p0 = __byte_perm(v[mm], 0, 0x4140);
                    const uint32_t p1 = __byte_perm(v[mm], 0, 0x4342);
                    acc[mm] = __hfma2(*(const half2 *) &p0, Y[2*k + 0], acc[mm]);
                    acc[mm] = __hfma2(*(const half2 *) &p1, Y[2*k + 1], acc[mm]);
                }
            }
            // scales 8n + c/2 + {0,2,4,6}: bytes c/2 and c/2+2 of each 4-byte word
            const float sc[4] = {gp100_s8_f(SC.x, i0), gp100_s8_f(SC.x, i0 + 2), gp100_s8_f(SC.y, i0), gp100_s8_f(SC.y, i0 + 2)};
            float s = 0.0f;
#pragma unroll
            for (int mm = 0; mm < 4; mm++) {
                s = fmaf(sc[mm], fmaf(__half2float(__hadd(__low2half(acc[mm]), __high2half(acc[mm]))), rs[mm], so[mm]), s);
            }
            if (act) {
                sum[r] = fmaf(__half2float(__ushort_as_half((unsigned short) (DW & 0xFFFF))), s, sum[r]);
            }
        }
    }

    gp100_store<R, GLU>(sum, dst, row0, nrows, lane);
#else
    GGML_UNUSED_VARS(vW, vG, y, ys, s16, dst, nrows, nsb, stride_row);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

template <int R, bool GLU>
static __global__ void __launch_bounds__(128) gp100_mmvq_q6_K(
        const void * __restrict__ vW, const void * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    gp100_mmvq_q6_K_body<R, GLU>(vW, vG, y, ys, s16, dst, nrows, nsb, stride_row);
#else
    GGML_UNUSED_VARS(vW, vG, y, ys, s16, dst, nrows, nsb, stride_row);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Q6_K with 2..8 columns: same staging and unpack as gp100_mmvq_q6_K, one accumulator set per column.
template <int R, int NC>
static __global__ void __launch_bounds__(128) gp100_mmvq_q6_K_nc(
        const void * __restrict__ vW, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row, const int stride_dst) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int RT = R;
    const int K = nsb * QK_K;
    constexpr int STAGE_U4 = 56; // >= (15 + 4*210 + 15) / 16
    __shared__ uint4 stage[4][RT][STAGE_U4];

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int g = lane / 8;
    const int t = lane % 8;
    const int n = t / 4;
    const int c4 = t % 4;
    const int i0 = c4 / 2;
    const float offm = (c4 & 1) ? 0.0f : -32.0f;

    const uint4 * gp[RT];
    int mis[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        const uintptr_t a = (uintptr_t) ((const block_q6_K *) vW + (int64_t) min(row0 + r % R, nrows - 1) * stride_row);
        gp[r]  = (const uint4 *) (a & ~(uintptr_t) 15);
        mis[r] = a & 15;
    }

    float sum[RT][NC];
#pragma unroll
    for (int r = 0; r < RT; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            sum[r][c] = 0.0f;
        }
    }

    const int nit = (nsb + 3) / 4;
    for (int it = 0; it < nit; it++) {
        const int  sb   = 4 * it + g;
        const bool act  = sb < nsb;
        // activation reads use a clamped super-block so they are unconditional (identical for every row, so the
        // compiler loads them once per column rather than once per row); act gates only the accumulation
        const int  sbc  = act ? sb : nsb - 1;
        const int  nblk = min(nsb - 4 * it, 4);

        int m[RT];
        uint4 v0[RT], v1[RT];
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const int off = mis[r] + 840 * it;
            const uint4 * src = gp[r] + (off >> 4);
            m[r] = off & 15;
            const int nu4 = (m[r] + 210 * nblk + 15) >> 4; // only the 16-byte chunks that hold these blocks
            v0[r] = lane      < nu4 ? __ldg(src + lane)      : make_uint4(0, 0, 0, 0);
            v1[r] = lane + 32 < nu4 ? __ldg(src + lane + 32) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < RT; r++) {
            stage[warp][r][lane] = v0[r];
            if (lane + 32 < STAGE_U4) {
                stage[warp][r][lane + 32] = v1[r];
            }
        }
        __syncwarp();

        // per-column scales and -32 offsets do not depend on the row: load them once per iteration
        float rsc[NC][4], soc[NC][4];
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const float2 * ysc = ys + (int64_t) c * (K / 32);
            const float4 rs01 = __ldg((const float4 *) (ysc + sbc * 8 + 4 * n));
            const float4 rs23 = __ldg((const float4 *) (ysc + sbc * 8 + 4 * n + 2));
            rsc[c][0] = rs01.x; rsc[c][1] = rs01.z; rsc[c][2] = rs23.x; rsc[c][3] = rs23.z;
            const float * sp = s16 + (int64_t) c * (K / 16) + sbc * 16 + 8 * n + i0;
#pragma unroll
            for (int mm = 0; mm < 4; mm++) {
                soc[c][mm] = __ldg(sp + 2 * mm) * offm;
            }
        }
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint8_t  * bb  = (const uint8_t *) &stage[warp][r][0] + m[r] + 210 * g; // this group's block
            const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
            const uint32_t   shf = ((uintptr_t) bb & 3) * 8;
            auto ld8 = [&](const int byteoff) {
                const uint32_t * q = w + byteoff / 4;
                return make_uint2(__funnelshift_r(q[0], q[1], shf), __funnelshift_r(q[1], q[2], shf));
            };
            const uint2    L0 = ld8(64 * n + 8 * c4);
            const uint2    L1 = ld8(64 * n + 32 + 8 * c4);
            const uint2    QH = ld8(128 + 32 * n + 8 * c4);
            const uint2    SC = ld8(192 + 8 * n);
            const uint32_t DW = __funnelshift_r(w[52], w[53], shf);

            uint32_t wv[4][4]; // [run mm][2k + half]: this row's 32 weights as subnormal half2
            const uint32_t l0w[2] = {L0.x, L0.y};
            const uint32_t l1w[2] = {L1.x, L1.y};
            const uint32_t hw[2]  = {QH.x, QH.y};
#pragma unroll
            for (int k = 0; k < 2; k++) {
                const uint32_t a = l0w[k], b = l1w[k], h = hw[k];
                const uint32_t v[4] = {
                    ( a       & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4),
                    ( b       & 0x0F0F0F0Fu) | ((h & 0x0C0C0C0Cu) << 2),
                    ((a >> 4) & 0x0F0F0F0Fu) | ( h & 0x30303030u),
                    ((b >> 4) & 0x0F0F0F0Fu) | ((h >> 2) & 0x30303030u)};
#pragma unroll
                for (int mm = 0; mm < 4; mm++) {
                    wv[mm][2*k]     = __byte_perm(v[mm], 0, 0x4140);
                    wv[mm][2*k + 1] = __byte_perm(v[mm], 0, 0x4342);
                }
            }
            const float sc[4] = {gp100_s8_f(SC.x, i0), gp100_s8_f(SC.x, i0 + 2), gp100_s8_f(SC.y, i0), gp100_s8_f(SC.y, i0 + 2)};
            const float dd = __half2float(__ushort_as_half((unsigned short) (DW & 0xFFFF)));
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const uint4 * yp = (const uint4 *) (y + (int64_t) c * K + sbc * 256 + 128 * n + 8 * c4);
                const uint4 yv[4] = {__ldg(yp), __ldg(yp + 4), __ldg(yp + 8), __ldg(yp + 12)};
                float sacc = 0.0f;
#pragma unroll
                for (int mm = 0; mm < 4; mm++) {
                    const half2 * Y = (const half2 *) &yv[mm];
                    half2 acc = __float2half2_rn(0.0f);
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        acc = __hfma2(*(const half2 *) &wv[mm][i], Y[i], acc);
                    }
                    sacc = fmaf(sc[mm], fmaf(__half2float(__hadd(__low2half(acc), __high2half(acc))), rsc[c][mm], soc[c][mm]), sacc);
                }
                if (act) {
                    sum[r][c] = fmaf(dd, sacc, sum[r][c]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
            float v = sum[r][c];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFF, v, o);
            }
            if (lane == 0 && row0 + r < nrows) {
                dst[(int64_t) c * stride_dst + row0 + r] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Q3_K: 110-byte blocks (hmask[32], qs[64], scales[12], d), 16 sub-blocks of 16 with signed 6-bit scales.
// Weight 128n + 32j + l = ((qs[32n+l] >> 2j) & 3) + 4 * (hmask[l] >> (4n+j) & 1) - 4. Staged like Q6_K
// (a warp's 4 consecutive blocks = 440 contiguous bytes, one 16-byte load per lane); thread t of a group owns
// half n = t/4 and positions l = 8*(t%4)..+7 of the four 32-runs of that half. q + 4 (0..7) is used as a
// subnormal half; the -4 is removed in fp32 with the per-16 sums, once per sub-block (even thread of a pair).
template <int R, bool GLU>
static __global__ void __launch_bounds__(128) gp100_mmvq_q3_K(
        const void * __restrict__ vW, const void * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int RT = GLU ? 2*R : R;
    constexpr int BS = sizeof(block_q3_K); // 110
    constexpr int STAGE_U4 = (15 + 4*BS + 15) / 16 + 1; // + 1: funnel-shifted reads may touch one word past the end
    __shared__ uint4 stage[4][RT][STAGE_U4];

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int g = lane / 8;
    const int t = lane % 8;
    const int n = t / 4;
    const int c = t % 4;
    const int i0 = c / 2;
    const float offm = (c & 1) ? 0.0f : -4.0f;
    // scale words for this half: n=0 -> sub-blocks 0..3 and 4..7, n=1 -> 8..11 and 12..15
    const int sA  = 4 * n;     // low nibble source: A (n=0) or A >> 4 (n=1); same for B
    const int sC0 = 4 * n;     // high 2 bits of sub-blocks 0..3 / 8..11 from C >> (0 / 4)
    const int sC1 = 2 + 4 * n; // high 2 bits of sub-blocks 4..7 / 12..15 from C >> (2 / 6)

    const uint4 * gp[RT];
    int mis[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        const uintptr_t a = (uintptr_t) ((const block_q3_K *) ((GLU && r >= R) ? vG : vW) + (int64_t) min(row0 + r % R, nrows - 1) * stride_row);
        gp[r]  = (const uint4 *) (a & ~(uintptr_t) 15);
        mis[r] = a & 15;
    }

    float sum[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        sum[r] = 0.0f;
    }

    const int nit = (nsb + 3) / 4;
    for (int it = 0; it < nit; it++) {
        const int  sb   = 4 * it + g;
        const bool act  = sb < nsb;
        const int  nblk = min(nsb - 4 * it, 4);

        int m[RT];
        uint4 v0[RT];
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const int off = mis[r] + 4 * BS * it;
            m[r] = off & 15;
            const int nu4 = (m[r] + BS * nblk + 15) >> 4;
            v0[r] = lane < nu4 ? __ldg(gp[r] + (off >> 4) + lane) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < RT; r++) {
            if (lane < STAGE_U4) {
                stage[warp][r][lane] = v0[r];
            }
        }
        __syncwarp();

        const uint4 zero4 = make_uint4(0, 0, 0, 0);
        const uint4 * yp = (const uint4 *) (y + sb * 256 + 128 * n + 8 * c);
        const uint4 yv[4] = {act ? __ldg(yp) : zero4, act ? __ldg(yp + 4) : zero4, act ? __ldg(yp + 8) : zero4, act ? __ldg(yp + 12) : zero4};
        const float4 rs01 = act ? __ldg((const float4 *) (ys + sb * 8 + 4 * n))     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 rs23 = act ? __ldg((const float4 *) (ys + sb * 8 + 4 * n + 2)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float  rs[4] = {rs01.x, rs01.z, rs23.x, rs23.z};
        const float * sp = s16 + sb * 16 + 8 * n + i0;
        const float  so[4] = {act ? __ldg(sp + 0) * offm : 0.0f, act ? __ldg(sp + 2) * offm : 0.0f,
                              act ? __ldg(sp + 4) * offm : 0.0f, act ? __ldg(sp + 6) * offm : 0.0f};

#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint8_t  * bb  = (const uint8_t *) &stage[warp][r][0] + m[r] + BS * g; // this group's block
            const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
            const uint32_t   shf = ((uintptr_t) bb & 3) * 8;
            auto ld4 = [&](const int byteoff) { // 4 bytes at a 2-aligned offset
                const uint32_t * q = w + byteoff / 4;
                return __funnelshift_r(q[0], q[1], shf);
            };
            const uint32_t QS[2] = {ld4(32 + 32 * n + 8 * c), ld4(32 + 32 * n + 8 * c + 4)};
            const uint32_t HM[2] = {ld4(8 * c), ld4(8 * c + 4)};
            const uint32_t A = ld4(96), B = ld4(100), C = ld4(104);
            const uint32_t DW = ld4(108);
            const uint32_t W0 = ((A >> sA) & 0x0F0F0F0Fu) | (((C >> sC0) & 0x03030303u) << 4); // sub-blocks 8n + 0..3
            const uint32_t W1 = ((B >> sA) & 0x0F0F0F0Fu) | (((C >> sC1) & 0x03030303u) << 4); // sub-blocks 8n + 4..7

            half2 acc[4];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                acc[j] = __float2half2_rn(0.0f);
            }
#pragma unroll
            for (int k = 0; k < 2; k++) { // 4 bytes = positions 8c+4k .. +3
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const uint32_t v  = ((QS[k] >> (2 * j)) & 0x03030303u) | (((HM[k] >> (4 * n + j)) & 0x01010101u) << 2);
                    const half2 * Y   = (const half2 *) &yv[j];
                    const uint32_t p0 = __byte_perm(v, 0, 0x4140);
                    const uint32_t p1 = __byte_perm(v, 0, 0x4342);
                    acc[j] = __hfma2(*(const half2 *) &p0, Y[2*k + 0], acc[j]);
                    acc[j] = __hfma2(*(const half2 *) &p1, Y[2*k + 1], acc[j]);
                }
            }
            // sub-block 8n + 2j + c/2: j=0,1 -> bytes i0, i0+2 of W0; j=2,3 -> bytes i0, i0+2 of W1
            const float sc[4] = {gp100_byte_f(W0, i0) - 32.0f, gp100_byte_f(W0, i0 + 2) - 32.0f,
                                 gp100_byte_f(W1, i0) - 32.0f, gp100_byte_f(W1, i0 + 2) - 32.0f};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                s = fmaf(sc[j], fmaf(__half2float(__hadd(__low2half(acc[j]), __high2half(acc[j]))), rs[j], so[j]), s);
            }
            if (act) {
                sum[r] = fmaf(__half2float(__ushort_as_half((unsigned short) (DW & 0xFFFF))), s, sum[r]);
            }
        }
    }

    gp100_store<R, GLU>(sum, dst, row0, nrows, lane);
#else
    GGML_UNUSED_VARS(vW, vG, y, ys, s16, dst, nrows, nsb, stride_row);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Blocks of 32 weights with one fp16 scale: Q8_0 (34 bytes) and IQ4_NL (18 bytes). For K % 256 == 0 a row
// is 16-byte aligned and so is every run of 32 blocks (1088 / 576 bytes), so a warp stages 32 blocks of a
// row with aligned 16-byte loads and each lane takes one block from shared memory (2-byte aligned there,
// read with funnel shifts). Values are used +128 as unsigned subnormal halves (Q8_0: q ^ 0x80; IQ4_NL: the
// kvalues_iq4nl table stored +128, looked up like IQ4_XS); the 128 * sum(x) this adds is removed in fp32.
template <ggml_type type> struct gp100_b32;
template <> struct gp100_b32<GGML_TYPE_Q8_0>   { typedef block_q8_0   block; };
template <> struct gp100_b32<GGML_TYPE_IQ4_NL> { typedef block_iq4_nl block; };

// KS: how many of the block's four warps cooperate on one row group, each taking every KS-th chunk of K.
// KS = 1 is one warp per R rows over the whole K; KS = 4 shortens that chain fourfold for short matrices.
template <ggml_type type, int R, bool GLU, int KS>
static __global__ void __launch_bounds__(128) gp100_mmvq_b32(
        const void * __restrict__ vW, const void * __restrict__ vG, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int RT = GLU ? 2*R : R;
    typedef typename gp100_b32<type>::block block;
    constexpr int BS     = sizeof(block);
    constexpr int SEG_U4 = 32 * BS / sizeof(uint4); // Q8_0 68, IQ4_NL 36
    static_assert(32 * BS % sizeof(uint4) == 0, "32 blocks must be a whole number of uint4");
    constexpr uint32_t T0 = 0x3F2D1801u, T1 = 0x766A5D4Fu, T2 = 0xA6998D81u, T3 = 0xF1D9C5B5u; // kvalues_iq4nl + 128
    __shared__ uint4 stage[4][RT][SEG_U4 + 1]; // +1: the funnel-shifted reads of lane 31 touch one word past its block
    GGML_UNUSED(s16);

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row0 = (blockIdx.x * (4 / KS) + warp / KS) * R;
    const int nb   = nsb * (QK_K / QK8_0); // blocks per row

    const uint4 * rowp[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        rowp[r] = (const uint4 *) ((const block *) ((GLU && r >= R) ? vG : vW) + (int64_t) min(row0 + r % R, nrows - 1) * stride_row);
    }

    float sum[RT];
#pragma unroll
    for (int r = 0; r < RT; r++) {
        sum[r] = 0.0f;
    }

    for (int c0 = warp % KS; c0 * 32 < nb; c0 += KS) {
        const int b0   = c0 * 32;
        const int nblk = min(nb - b0, 32);
        const int nu4  = (nblk * BS + 15) / 16;
        uint4 v0[RT], v1[RT], v2[RT];
#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint4 * src = rowp[r] + b0 * BS / 16;
            v0[r] = lane      < nu4 ? __ldg(src + lane)      : make_uint4(0, 0, 0, 0);
            v1[r] = lane + 32 < nu4 ? __ldg(src + lane + 32) : make_uint4(0, 0, 0, 0);
            v2[r] = SEG_U4 > 64 && lane + 64 < nu4 ? __ldg(src + lane + 64) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < RT; r++) {
            stage[warp][r][lane] = v0[r];
            if (lane + 32 < SEG_U4) {
                stage[warp][r][lane + 32] = v1[r];
            }
            if (lane + 64 < SEG_U4) {
                stage[warp][r][lane + 64] = v2[r];
            }
        }
        __syncwarp();

        const int  b   = b0 + lane;
        const bool act = lane < nblk;
        const uint4 zero4 = make_uint4(0, 0, 0, 0);
        const uint4 * yp = (const uint4 *) (y + 32 * b);
        const uint4 yv[4] = {act ? __ldg(yp) : zero4, act ? __ldg(yp + 1) : zero4, act ? __ldg(yp + 2) : zero4, act ? __ldg(yp + 3) : zero4};
        const float2 sc = act ? __ldg(ys + b) : make_float2(0.0f, 0.0f); // {rescale, sum}
        const half2 * Y = (const half2 *) yv;

#pragma unroll
        for (int r = 0; r < RT; r++) {
            const uint8_t  * bb  = (const uint8_t *) &stage[warp][r][0] + BS * lane; // this lane's block
            const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
            const uint32_t   shf = ((uintptr_t) bb & 3) * 8;          // 0 or 16
            const half       d   = __ushort_as_half((unsigned short) (__funnelshift_r(w[0], w[1], shf) & 0xFFFF));
            // qs start 2 bytes after d: word offset (shf+16)/32, shift (shf+16)%32
            const int      qo  = (shf + 16) / 32;
            const uint32_t qsh = (shf + 16) % 32;
            half2 acc = __float2half2_rn(0.0f);
            if constexpr (type == GGML_TYPE_Q8_0) {
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const uint32_t q  = __funnelshift_r(w[qo + k], w[qo + k + 1], qsh) ^ 0x80808080u; // q + 128, per byte
                    const uint32_t p0 = __byte_perm(q, 0, 0x4140);
                    const uint32_t p1 = __byte_perm(q, 0, 0x4342);
                    acc = __hfma2(*(const half2 *) &p0, Y[2*k + 0], acc);
                    acc = __hfma2(*(const half2 *) &p1, Y[2*k + 1], acc);
                }
            } else { // IQ4_NL: qs[j] low nibble = weight j, high = weight j+16 (same as an IQ4_XS sub-block)
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const uint32_t q  = __funnelshift_r(w[qo + k], w[qo + k + 1], qsh);
                    const uint32_t qx = q ^ 0x88888888u;
                    const uint32_t S  = ((q >> 1) & 0x44444444u) | 0x32103210u;
                    const uint32_t v0 = gp100_prmt(gp100_prmt(T0, T1, q),       gp100_prmt(T2, T3, qx),       S);
                    const uint32_t v1 = gp100_prmt(gp100_prmt(T0, T1, q >> 16), gp100_prmt(T2, T3, qx >> 16), S >> 16);
                    const uint32_t pa = __byte_perm(v0, 0, 0x4240); // w(4k),    w(4k+1)
                    const uint32_t pb = __byte_perm(v1, 0, 0x4240); // w(4k+2),  w(4k+3)
                    const uint32_t pc = __byte_perm(v0, 0, 0x4341); // w(16+4k), w(17+4k)
                    const uint32_t pd = __byte_perm(v1, 0, 0x4341); // w(18+4k), w(19+4k)
                    acc = __hfma2(*(const half2 *) &pa, Y[2*k + 0],     acc);
                    acc = __hfma2(*(const half2 *) &pb, Y[2*k + 1],     acc);
                    acc = __hfma2(*(const half2 *) &pc, Y[8 + 2*k + 0], acc);
                    acc = __hfma2(*(const half2 *) &pd, Y[8 + 2*k + 1], acc);
                }
            }
            const float s = __half2float(__hadd(__low2half(acc), __high2half(acc)));
            if (act) {
                sum[r] = fmaf(__half2float(d), fmaf(s, sc.x, -128.0f * sc.y), sum[r]);
            }
        }
    }

    if constexpr (KS == 1) {
        gp100_store<R, GLU>(sum, dst, row0, nrows, lane);
    } else {
        gp100_store_ksplit<R, GLU>(sum, dst, row0, nrows, lane, warp);
    }
#else
    GGML_UNUSED_VARS(vW, vG, y, ys, s16, dst, nrows, nsb, stride_row);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Q8_0 with contiguous rows of NB <= 8 blocks: a warp takes 32*Q consecutive blocks, that is 32*Q/NB rows, so all lanes have work
template <int NB, int Q, int NC>
static __global__ void __launch_bounds__(128) gp100_mmvq_q8_0_short(
        const char * __restrict__ W, const half * __restrict__ y, const float2 * __restrict__ ys, float * __restrict__ dst, const int nrows, const int stride_dst) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int SEG_U4 = Q * 68; // 32 blocks are 1088 bytes
    constexpr int NL     = (SEG_U4 + WARP_SIZE - 1) / WARP_SIZE;
    __shared__ uint4 stage[4][SEG_U4 + 1]; // +1: the funnel-shifted reads of the last block touch one word past it

    const int     lane  = threadIdx.x % WARP_SIZE;
    const int     warp  = threadIdx.x / WARP_SIZE;
    const int64_t b0    = ((int64_t) blockIdx.x * 4 + warp) * Q * 32;
    const int64_t total = (int64_t) nrows * NB;
    const int     nu4   = (max((int64_t) 0, min(total - b0, (int64_t) Q * 32)) * 34 + 15) / 16;

    const uint4 * src = (const uint4 *) (W + b0 * 34);
    uint4 v[NL];
#pragma unroll
    for (int i = 0; i < NL; i++) {
        const int j = i * WARP_SIZE + lane;
        v[i] = j < nu4 ? __ldg(src + j) : make_uint4(0, 0, 0, 0);
    }
    const int     c  = lane % NB;
    uint4  yv[NC][4];
    float2 sc[NC]; // {rescale, sum}
#pragma unroll
    for (int n = 0; n < NC; n++) {
        const uint4 * yp = (const uint4 *) (y + 32 * (n * NB + c));
#pragma unroll
        for (int k = 0; k < 4; k++) {
            yv[n][k] = __ldg(yp + k);
        }
        sc[n] = __ldg(ys + n * NB + c);
    }
#pragma unroll
    for (int i = 0; i < NL; i++) {
        const int j = i * WARP_SIZE + lane;
        if (j < SEG_U4) {
            stage[warp][j] = v[i];
        }
    }
    __syncwarp();

    float sum[NC * Q];
#pragma unroll
    for (int i = 0; i < Q; i++) {
        const uint8_t  * bb  = (const uint8_t *) &stage[warp][0] + 34 * (i * 32 + lane);
        const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
        const uint32_t   shf = ((uintptr_t) bb & 3) * 8; // 0 or 16
        const half       d   = __ushort_as_half((unsigned short) (__funnelshift_r(w[0], w[1], shf) & 0xFFFF));
        const int        qo  = (shf + 16) / 32;
        const uint32_t   qsh = (shf + 16) % 32;
        half2 acc[NC];
#pragma unroll
        for (int n = 0; n < NC; n++) {
            acc[n] = __float2half2_rn(0.0f);
        }
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const uint32_t q  = __funnelshift_r(w[qo + k], w[qo + k + 1], qsh) ^ 0x80808080u; // q + 128, per byte
            const uint32_t p0 = __byte_perm(q, 0, 0x4140);
            const uint32_t p1 = __byte_perm(q, 0, 0x4342);
#pragma unroll
            for (int n = 0; n < NC; n++) {
                const half2 * Y = (const half2 *) yv[n];
                acc[n] = __hfma2(*(const half2 *) &p0, Y[2*k + 0], acc[n]);
                acc[n] = __hfma2(*(const half2 *) &p1, Y[2*k + 1], acc[n]);
            }
        }
#pragma unroll
        for (int n = 0; n < NC; n++) {
            const float s = __half2float(__hadd(__low2half(acc[n]), __high2half(acc[n])));
            sum[n * Q + i] = __half2float(d) * fmaf(s, sc[n].x, -128.0f * sc[n].y);
        }
    }
#pragma unroll
    for (int i = 0; i < NC * Q; i++) {
#pragma unroll
        for (int o = NB / 2; o > 0; o >>= 1) {
            sum[i] += __shfl_xor_sync(0xFFFFFFFF, sum[i], o);
        }
        const int64_t b = b0 + (i % Q) * 32 + lane;
        if (c == 0 && b < total) {
            dst[(int64_t) (i / Q) * stride_dst + b / NB] = sum[i];
        }
    }
#else
    GGML_UNUSED_VARS(W, y, ys, dst, nrows, stride_dst);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

template <int NB, int NC>
static void gp100_launch_q8_0_short(const ggml_tensor * src0, const half * y, const float2 * ys, float * dst, const int stride_dst, cudaStream_t stream) {
    const int64_t nblk = src0->ne[1] * NB;
    const char *  W    = (const char *) src0->data;
    if (nblk >= 32768) {
        gp100_mmvq_q8_0_short<NB, 4, NC><<<(nblk + 511) / 512, 128, 0, stream>>>(W, y, ys, dst, src0->ne[1], stride_dst);
    } else {
        gp100_mmvq_q8_0_short<NB, 1, NC><<<(nblk + 127) / 128, 128, 0, stream>>>(W, y, ys, dst, src0->ne[1], stride_dst);
    }
}

template <int NB>
static void gp100_dispatch_q8_0_short(const ggml_tensor * src0, const half * y, const float2 * ys, float * dst, const int ncols, const int stride_dst, cudaStream_t stream) {
    switch (ncols) {
        case 1: gp100_launch_q8_0_short<NB, 1>(src0, y, ys, dst, stride_dst, stream); break;
        case 2: gp100_launch_q8_0_short<NB, 2>(src0, y, ys, dst, stride_dst, stream); break;
        case 3: gp100_launch_q8_0_short<NB, 3>(src0, y, ys, dst, stride_dst, stream); break;
        case 4: gp100_launch_q8_0_short<NB, 4>(src0, y, ys, dst, stride_dst, stream); break;
        default: GGML_ABORT("Q8_0 with short rows supports 1..4 columns");
    }
}

static bool gp100_is_q8_0_short(const ggml_tensor * src0) {
    return src0->type == GGML_TYPE_Q8_0 && (src0->ne[0] == 128 || src0->ne[0] == 256) && src0->ne[1] >= 64 && src0->nb[1] == ggml_row_size(src0->type, src0->ne[0]);
}

// Q8_0 (and IQ4_NL, not dispatched: slower than the generic kernel) with 2..8 columns: gp100_mmvq_b32's staging, each lane's block unpacked ONCE into 16 half2 registers,
// then every column FMA'd against them. Activation reads use a clamped block index so they are unconditional (and
// identical for every row, so they are loaded once per column; see gp100_mmvq_q6_K_nc); `act` gates only the sum.
template <ggml_type type, int R, int KS, int NC>
static __global__ void __launch_bounds__(128) gp100_mmvq_b32_nc(
        const void * __restrict__ vW, const half * __restrict__ y, const float2 * __restrict__ ys,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row, const int stride_dst) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    typedef typename gp100_b32<type>::block block;
    constexpr int BS     = sizeof(block);
    constexpr int SEG_U4 = 32 * BS / sizeof(uint4);
    constexpr uint32_t T0 = 0x3F2D1801u, T1 = 0x766A5D4Fu, T2 = 0xA6998D81u, T3 = 0xF1D9C5B5u; // kvalues_iq4nl + 128
    __shared__ uint4 stage[4][R][SEG_U4 + 1];

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row0 = (blockIdx.x * (4 / KS) + warp / KS) * R;
    const int nb   = nsb * (QK_K / QK8_0);
    const int K    = nb * QK8_0;

    const uint4 * rowp[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        rowp[r] = (const uint4 *) ((const block *) vW + (int64_t) min(row0 + r, nrows - 1) * stride_row);
    }

    float sum[NC * R]; // [c][r]: the store helpers see NC*R rows, and dst row c*R + r is mapped below
#pragma unroll
    for (int i = 0; i < NC * R; i++) {
        sum[i] = 0.0f;
    }

    for (int c0 = warp % KS; c0 * 32 < nb; c0 += KS) {
        const int b0   = c0 * 32;
        const int nblk = min(nb - b0, 32);
        const int nu4  = (nblk * BS + 15) / 16;
        uint4 v0[R], v1[R], v2[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint4 * src = rowp[r] + b0 * BS / 16;
            v0[r] = lane      < nu4 ? __ldg(src + lane)      : make_uint4(0, 0, 0, 0);
            v1[r] = lane + 32 < nu4 ? __ldg(src + lane + 32) : make_uint4(0, 0, 0, 0);
            v2[r] = SEG_U4 > 64 && lane + 64 < nu4 ? __ldg(src + lane + 64) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < R; r++) {
            stage[warp][r][lane] = v0[r];
            if (lane + 32 < SEG_U4) {
                stage[warp][r][lane + 32] = v1[r];
            }
            if (lane + 64 < SEG_U4) {
                stage[warp][r][lane + 64] = v2[r];
            }
        }
        __syncwarp();

        const bool act = lane < nblk;
        const int  bc  = act ? b0 + lane : nb - 1;

#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint8_t  * bb  = (const uint8_t *) &stage[warp][r][0] + BS * lane;
            const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
            const uint32_t   shf = ((uintptr_t) bb & 3) * 8;
            const half       d   = __ushort_as_half((unsigned short) (__funnelshift_r(w[0], w[1], shf) & 0xFFFF));
            const int      qo  = (shf + 16) / 32;
            const uint32_t qsh = (shf + 16) % 32;
            uint32_t wv[16]; // this lane's 32 weights (+128) as subnormal half2, in y order
            if constexpr (type == GGML_TYPE_Q8_0) {
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const uint32_t q = __funnelshift_r(w[qo + k], w[qo + k + 1], qsh) ^ 0x80808080u;
                    wv[2*k + 0] = __byte_perm(q, 0, 0x4140);
                    wv[2*k + 1] = __byte_perm(q, 0, 0x4342);
                }
            } else {
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const uint32_t q  = __funnelshift_r(w[qo + k], w[qo + k + 1], qsh);
                    const uint32_t qx = q ^ 0x88888888u;
                    const uint32_t S  = ((q >> 1) & 0x44444444u) | 0x32103210u;
                    const uint32_t v0 = gp100_prmt(gp100_prmt(T0, T1, q),       gp100_prmt(T2, T3, qx),       S);
                    const uint32_t v1 = gp100_prmt(gp100_prmt(T0, T1, q >> 16), gp100_prmt(T2, T3, qx >> 16), S >> 16);
                    wv[2*k + 0]     = __byte_perm(v0, 0, 0x4240);
                    wv[2*k + 1]     = __byte_perm(v1, 0, 0x4240);
                    wv[8 + 2*k + 0] = __byte_perm(v0, 0, 0x4341);
                    wv[8 + 2*k + 1] = __byte_perm(v1, 0, 0x4341);
                }
            }
            const float df = __half2float(d);
#pragma unroll
            for (int c = 0; c < NC; c++) {
                const uint4 * yp = (const uint4 *) (y + (int64_t) c * K + 32 * bc);
                const uint4 yv[4] = {__ldg(yp), __ldg(yp + 1), __ldg(yp + 2), __ldg(yp + 3)};
                const float2 sc = __ldg(ys + (int64_t) c * nb + bc);
                const half2 * Y = (const half2 *) yv;
                half2 acc = __float2half2_rn(0.0f);
#pragma unroll
                for (int i = 0; i < 16; i++) {
                    acc = __hfma2(*(const half2 *) &wv[i], Y[i], acc);
                }
                const float sv = __half2float(__hadd(__low2half(acc), __high2half(acc)));
                if (act) {
                    sum[c * R + r] = fmaf(df, fmaf(sv, sc.x, -128.0f * sc.y), sum[c * R + r]);
                }
            }
        }
    }

    // reduce like gp100_store / gp100_store_ksplit, then write column c of row r to dst[c * stride_dst + row0 + r]
#pragma unroll
    for (int i = 0; i < NC * R; i++) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum[i] += __shfl_xor_sync(0xFFFFFFFF, sum[i], o);
        }
    }
    if constexpr (KS > 1) {
        __shared__ float red[4][NC * R];
        if (lane == 0) {
#pragma unroll
            for (int i = 0; i < NC * R; i++) {
                red[warp][i] = sum[i];
            }
        }
        __syncthreads();
        if (warp != 0) {
            return;
        }
#pragma unroll
        for (int i = 0; i < NC * R; i++) {
            sum[i] = red[0][i] + red[1][i] + red[2][i] + red[3][i];
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < NC; c++) {
#pragma unroll
            for (int r = 0; r < R; r++) {
                if (row0 + r < nrows) {
                    dst[(int64_t) c * stride_dst + row0 + r] = sum[c * R + r];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, y, ys, dst, nrows, nsb, stride_row, stride_dst);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Q3_K with 2..8 columns: gp100_mmvq_q3_K's staging and unpack, each row's 32 weights per thread unpacked once,
// then every column FMA'd against them. Activation reads use a clamped super-block (unconditional, shared across
// rows); `act` gates only the accumulation.
template <int R, int NC>
static __global__ void __launch_bounds__(128) gp100_mmvq_q3_K_nc(
        const void * __restrict__ vW, const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row, const int stride_dst) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    constexpr int BS = sizeof(block_q3_K); // 110
    constexpr int STAGE_U4 = (15 + 4*BS + 15) / 16 + 1;
    __shared__ uint4 stage[4][R][STAGE_U4];
    const int K = nsb * QK_K;

    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row0 = (blockIdx.x * 4 + warp) * R;
    const int g = lane / 8;
    const int t = lane % 8;
    const int n = t / 4;
    const int c = t % 4;
    const int i0 = c / 2;
    const float offm = (c & 1) ? 0.0f : -4.0f;
    const int sA  = 4 * n;
    const int sC0 = 4 * n;
    const int sC1 = 2 + 4 * n;

    const uint4 * gp[R];
    int mis[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
        const uintptr_t a = (uintptr_t) ((const block_q3_K *) vW + (int64_t) min(row0 + r, nrows - 1) * stride_row);
        gp[r]  = (const uint4 *) (a & ~(uintptr_t) 15);
        mis[r] = a & 15;
    }

    float sum[R][NC];
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int cc = 0; cc < NC; cc++) {
            sum[r][cc] = 0.0f;
        }
    }

    const int nit = (nsb + 3) / 4;
    for (int it = 0; it < nit; it++) {
        const int  sb   = 4 * it + g;
        const bool act  = sb < nsb;
        const int  sbc  = act ? sb : nsb - 1;
        const int  nblk = min(nsb - 4 * it, 4);

        int m[R];
        uint4 v0[R];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const int off = mis[r] + 4 * BS * it;
            m[r] = off & 15;
            const int nu4 = (m[r] + BS * nblk + 15) >> 4;
            v0[r] = lane < nu4 ? __ldg(gp[r] + (off >> 4) + lane) : make_uint4(0, 0, 0, 0);
        }
        __syncwarp();
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (lane < STAGE_U4) {
                stage[warp][r][lane] = v0[r];
            }
        }
        __syncwarp();

        // per-column activation scales and -4 offsets, independent of the row
        float rs[NC][4], so[NC][4];
#pragma unroll
        for (int cc = 0; cc < NC; cc++) {
            const float2 * ysc = ys + (int64_t) cc * (K / 32);
            const float4 rs01 = __ldg((const float4 *) (ysc + sbc * 8 + 4 * n));
            const float4 rs23 = __ldg((const float4 *) (ysc + sbc * 8 + 4 * n + 2));
            rs[cc][0] = rs01.x; rs[cc][1] = rs01.z; rs[cc][2] = rs23.x; rs[cc][3] = rs23.z;
            const float * sp = s16 + (int64_t) cc * (K / 16) + sbc * 16 + 8 * n + i0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                so[cc][j] = __ldg(sp + 2 * j) * offm;
            }
        }

#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint8_t  * bb  = (const uint8_t *) &stage[warp][r][0] + m[r] + BS * g;
            const uint32_t * w   = (const uint32_t *) ((uintptr_t) bb & ~(uintptr_t) 3);
            const uint32_t   shf = ((uintptr_t) bb & 3) * 8;
            auto ld4 = [&](const int byteoff) {
                const uint32_t * q = w + byteoff / 4;
                return __funnelshift_r(q[0], q[1], shf);
            };
            const uint32_t QS[2] = {ld4(32 + 32 * n + 8 * c), ld4(32 + 32 * n + 8 * c + 4)};
            const uint32_t HM[2] = {ld4(8 * c), ld4(8 * c + 4)};
            const uint32_t A = ld4(96), B = ld4(100), C = ld4(104);
            const uint32_t DW = ld4(108);
            const uint32_t W0 = ((A >> sA) & 0x0F0F0F0Fu) | (((C >> sC0) & 0x03030303u) << 4);
            const uint32_t W1 = ((B >> sA) & 0x0F0F0F0Fu) | (((C >> sC1) & 0x03030303u) << 4);

            uint32_t wv[4][4]; // [run j][2k + half]
#pragma unroll
            for (int k = 0; k < 2; k++) {
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const uint32_t v = ((QS[k] >> (2 * j)) & 0x03030303u) | (((HM[k] >> (4 * n + j)) & 0x01010101u) << 2);
                    wv[j][2*k + 0] = __byte_perm(v, 0, 0x4140);
                    wv[j][2*k + 1] = __byte_perm(v, 0, 0x4342);
                }
            }
            const float sc[4] = {gp100_byte_f(W0, i0) - 32.0f, gp100_byte_f(W0, i0 + 2) - 32.0f,
                                 gp100_byte_f(W1, i0) - 32.0f, gp100_byte_f(W1, i0 + 2) - 32.0f};
            const float dd = __half2float(__ushort_as_half((unsigned short) (DW & 0xFFFF)));
#pragma unroll
            for (int cc = 0; cc < NC; cc++) {
                const uint4 * yp = (const uint4 *) (y + (int64_t) cc * K + sbc * 256 + 128 * n + 8 * c);
                const uint4 yv[4] = {__ldg(yp), __ldg(yp + 4), __ldg(yp + 8), __ldg(yp + 12)};
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const half2 * Y = (const half2 *) &yv[j];
                    half2 acc = __float2half2_rn(0.0f);
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        acc = __hfma2(*(const half2 *) &wv[j][i], Y[i], acc);
                    }
                    s = fmaf(sc[j], fmaf(__half2float(__hadd(__low2half(acc), __high2half(acc))), rs[cc][j], so[cc][j]), s);
                }
                if (act) {
                    sum[r][cc] = fmaf(dd, s, sum[r][cc]);
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int cc = 0; cc < NC; cc++) {
            float v = sum[r][cc];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                v += __shfl_xor_sync(0xFFFFFFFF, v, o);
            }
            if (lane == 0 && row0 + r < nrows) {
                dst[(int64_t) cc * stride_dst + row0 + r] = v;
            }
        }
    }
#else
    GGML_UNUSED_VARS(vW, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// Columns of a matmul operand: its rows, or its ne[2] when it is [K, 1, n] (one token per sequence), else 0.
static int64_t gp100_ncols(const ggml_tensor * t) {
    return t->ne[2] == 1 ? t->ne[1] : (t->ne[1] == 1 ? t->ne[2] : 0);
}
static int64_t gp100_col_stride(const ggml_tensor * t) {
    return (t->ne[2] == 1 ? t->nb[1] : t->nb[2]) / sizeof(float);
}

bool ggml_cuda_gp100_mmvq_supported(const int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
                                    const ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    if (cc != GGML_CUDA_CC_PASCAL || GGML_CUDA_CC_IS_AMD(cc) || GGML_CUDA_CC_IS_MTHREADS(cc)) {
        return false;
    }
    static const bool disabled = getenv("GGML_CUDA_GP100_MMVQ_DISABLE") != nullptr;
    if (disabled || ids || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src0->ne[1] < 16) {
        return false;
    }
    if (fusion) { // only the plain gate/up/SWIGLU fusion: no biases, no scales
        if (!fusion->gate || fusion->x_bias || fusion->gate_bias || fusion->x_scale || fusion->gate_scale ||
            fusion->shared_up || fusion->glu_limit != 0.0f ||
            fusion->glu_op != GGML_GLU_OP_SWIGLU || fusion->gate->type != src0->type ||
            fusion->gate->nb[1] != src0->nb[1] || (uintptr_t) fusion->gate->data % 16 != 0) {
            return false;
        }
    }
    switch (src0->type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q3_K:
            break;
        default:
            return false;
    }
    // 1 column (all types above), or 2..8 columns (Q4_K/Q5_K/IQ4_XS, no fusion). The columns are either src1's
    // rows (ne[1]) or, for one-token-per-sequence batches shaped [K, 1, n_seqs] (qwen35's ssm_out), its ne[2].
    const int64_t ncols = gp100_ncols(src1);
    if (gp100_is_q8_0_short(src0) && ncols >= 1 && ncols <= 4 && !fusion) {
        return gp100_ncols(dst) == ncols && src1->ne[1] == dst->ne[1] && src1->ne[3] == 1 && dst->nb[0] == sizeof(float) &&
               src0->ne[2] == 1 && src0->ne[3] == 1 && src1->nb[0] == sizeof(float) && (uintptr_t) src0->data % 16 == 0;
    }
    if (ncols < 1 || ncols > 8 || gp100_ncols(dst) != ncols || src1->ne[1] != dst->ne[1] ||
        (ncols > 1 && (fusion || (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K &&
                                  src0->type != GGML_TYPE_IQ4_XS &&
                                  src0->type != GGML_TYPE_Q3_K && !(src0->type == GGML_TYPE_Q8_0 && src0->ne[1] >= 2048) &&
                                  !(src0->type == GGML_TYPE_Q6_K && ncols <= 4))))) {
        // Multi-column Q8_0 takes large matrices only: at 4 columns it wins there (0.178 -> 0.085 ms) but the
        // 24-row alpha/beta projections run only 24 blocks and lose (8 -> 10 us each). IQ4_NL stays generic: its
        // multi-column kernel measured 0.96 vs 0.85 ms at 4 columns with 1, 2 or 4 rows per warp.
        // Q6_K's multi-column kernel (gp100_mmvq_q6_K_nc) loses to the generic int8 path at 5 columns in situ
        // (7.68 vs 6.18 ms per MTP verify batch) but wins at 4 concurrent sequences (batched decode 73.1 -> 74.2
        // tok/s aggregate), so it takes 2..4 columns only
        return false;
    }
    return src1->ne[3] == 1 && dst->nb[0] == sizeof(float) &&
           src0->ne[2] == 1 && src0->ne[3] == 1 && src1->nb[0] == sizeof(float) &&
           src0->ne[0] % QK_K == 0 && src0->nb[1] % 2 == 0 && (uintptr_t) src0->data % 16 == 0 &&
           (src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q3_K || src0->nb[1] % 16 == 0); // Q6_K/Q3_K are staged
           // Tiny Q8_0 matrices (ssm_alpha/beta, 24 rows/card) used to go back to the generic kernel, which won
           // 5.7 vs 10.1 us in situ because one warp per row walks all 160 weight blocks of K serially. The
           // K-split kernel splits that walk over the block's four warps, so they are admitted again.
}

typedef void (*gp100_mmvq_kernel_t)(const void *, const void *, const half *, const float2 *, const float *, float *, int, int, int);

template <gp100_mmvq_kernel_t kernel, int R, int KS = 1>
static void gp100_launch(const void * W, const void * G, const half * y, const float2 * ys, const float * s16, float * dst,
                         const int nrows, const int nsb, const int stride_row, cudaStream_t stream) {
    constexpr int RPB    = (4 / KS) * R;           // rows per block: 4 warps, KS of them sharing a row group
    const int     nblocks = (nrows + RPB - 1) / RPB;
    kernel<<<nblocks, 128, 0, stream>>>(W, G, y, ys, s16, dst, nrows, nsb, stride_row);
}

// rows per warp: 8 keeps the most loads in flight, but small matrices need more warps than that gives
// (Q5_K 512 rows: R=2 11.7 us, R=8 19.8 us); Q6_K is best at 4 (380 vs 370 at 2, 8704x5120).
// With GLU each warp row does two matrices, so R is halved to keep the same register budget.
// Rows per warp. Defaults: 8 keeps the most loads in flight on big matrices, small ones need more warps
// (Q5_K 512 rows: R=2 11.7 us, R=8 19.8 us); Q6_K is best at 4. With GLU each warp row does two matrices,
// so R is halved. GP100_RMAP="nrows:R,..." overrides R for matrices with exactly nrows rows (Q6_K: R <= 4),
// so shapes can be tuned in situ without rebuilding.
static int gp100_rows_override(const int nrows, const bool glu) {
    static std::vector<std::pair<int, int>> rmap = [] {
        std::vector<std::pair<int, int>> m;
        if (const char * e = getenv("GP100_RMAP")) {
            int n, r, used;
            while (sscanf(e, "%d:%d%n", &n, &r, &used) == 2) {
                m.emplace_back(n, r);
                e += used;
                if (*e != ',') break;
                e++;
            }
        }
        return m;
    }();
    for (const auto & [n, r] : rmap) {
        if (n == nrows) {
            return glu ? std::max(1, r / 2) : r;
        }
    }
    return 0;
}

template <bool GLU, int R>
static void gp100_dispatch_r(const ggml_type type, const void * W, const void * G, const half * y, const float2 * ys,
                             const float * s16, float * dst, const int nrows, const int nsb, const int stride_row, cudaStream_t stream) {
#define GP100_LAUNCH(K) gp100_launch<K, R>(W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream)
// Short matrices take the K-split kernel: four warps share a row group instead of taking a row each, which
// quarters the serial walk over K. 2048 is the same row count at which R already drops to 1.
#define GP100_LAUNCH_B32(T)                                                                                   \
    do {                                                                                                      \
        if (nrows < 2048) {                                                                                   \
            gp100_launch<(gp100_mmvq_b32<T, R, GLU, 4>), R, 4>(W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream); \
        } else {                                                                                              \
            gp100_launch<(gp100_mmvq_b32<T, R, GLU, 1>), R>(W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream);    \
        }                                                                                                     \
    } while (0)
    switch (type) {
        case GGML_TYPE_Q4_K:   GP100_LAUNCH((gp100_mmvq_kq<GGML_TYPE_Q4_K, R, GLU>)); break;
        case GGML_TYPE_Q5_K:   GP100_LAUNCH((gp100_mmvq_kq<GGML_TYPE_Q5_K, R, GLU>)); break;
        case GGML_TYPE_IQ4_XS: GP100_LAUNCH((gp100_mmvq_iq4_xs<R, GLU>));             break;
        case GGML_TYPE_Q8_0:
            if constexpr (R <= 4) {
                GP100_LAUNCH_B32(GGML_TYPE_Q8_0);
                break;
            }
            GGML_ABORT("Q8_0 supports at most 4 rows per warp");
        case GGML_TYPE_Q3_K:
            if constexpr (R <= 8) {
                GP100_LAUNCH((gp100_mmvq_q3_K<R, GLU>));
                break;
            }
            GGML_ABORT("Q3_K supports at most 8 rows per warp");
        case GGML_TYPE_IQ4_NL:
            if constexpr (R <= 4) {
                GP100_LAUNCH_B32(GGML_TYPE_IQ4_NL);
                break;
            }
            GGML_ABORT("IQ4_NL supports at most 4 rows per warp");
        case GGML_TYPE_Q6_K:
            // Must match the clamp in gp100_dispatch: only the non-GLU output head takes 8 rows. With GLU
            // the staging doubles, and <8, true> would need 4 x 16 x 896 = 57344 B of static shared memory,
            // over sm_60's 48 KB. CUDA 12.4's ptxas emits it anyway (it is never launched); 12.8 rejects it.
            if constexpr (R <= (GLU ? 2 : 8)) {
                GP100_LAUNCH((gp100_mmvq_q6_K<R, GLU>));
                break;
            }
            GGML_ABORT("Q6_K supports at most 8 rows per warp, 2 with GLU");
        default: GGML_ABORT("unsupported type for the GP100 MMVQ path");
    }
#undef GP100_LAUNCH
#undef GP100_LAUNCH_B32
}

template <bool GLU>
static void gp100_dispatch(const ggml_type type, const void * W, const void * G, const half * y, const float2 * ys,
                           const float * s16, float * dst, const int nrows, const int nsb, const int stride_row, cudaStream_t stream) {
    int R = gp100_rows_override(nrows, GLU);
    // The output head is the one Q6_K shape that wants 8 rows per warp rather than 4. It is 124160 rows,
    // and -sm tensor halves its K to 2560, so each row is only 10 super-blocks: the per-row setup and
    // epilogue dominate a very short inner loop, and it measures ~237 GB/s against ~466 for every other
    // Q6_K tensor. Eight rows amortise that. 4 warps x 8 rows x 896 B = 28672 B of staging still fits two
    // blocks per SM on GP100's 64 KB. Body tensors keep 4: they have long rows and want the occupancy.
    // Q3_K takes the same rule: the MTP draft head's output projection is Q3_K at 124160 rows x K 2560 and ran
    // ~136 GB/s at 4 rows per warp (staging is 480 B/row, so 8 rows fit in 15 KB).
    const bool q6k_wide = (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q3_K) && !GLU && nrows >= 32768;
    if (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q3_K) {
        R = std::min(R, q6k_wide ? 8 : (GLU ? 2 : 4)); // shared staging: 4 warps x RT rows x 896 (Q6_K) or 1088 (Q8_0) bytes
    }
    if (R == 0) {
        if (q6k_wide) {
            R = 8;
        } else if (type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q3_K) {
            R = GLU ? 2 : 4;
        } else if (type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL) {
            R = nrows < 2048 ? 1 : (GLU ? 2 : 4);
        } else {
            R = nrows < 2048 ? (GLU ? 1 : 2) : (GLU ? 4 : 8);
        }
    }
    switch (R) {
        case 1:  gp100_dispatch_r<GLU, 1>(type, W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream); break;
        case 2:  gp100_dispatch_r<GLU, 2>(type, W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream); break;
        case 4:  gp100_dispatch_r<GLU, 4>(type, W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream); break;
        default: gp100_dispatch_r<GLU, 8>(type, W, G, y, ys, s16, dst, nrows, nsb, stride_row, stream); break;
    }
}

// 2..8 columns: 4 rows per warp, R x NC accumulators per thread. In situ at 4 columns (batched decode, tok/s
// aggregate): R=1 42.8, R=2 62.3, R=4 74.3, R=8 66.9.
template <ggml_type type, int NC>
static void gp100_launch_nc(const void * W, const half * y, const float2 * ys, const float * s16, float * dst, const int nrows, const int nsb,
                            const int stride_row, const int stride_dst, cudaStream_t stream) {
    constexpr int R = 4;
    const int nblocks = (nrows + 4*R - 1) / (4*R);
    if constexpr (type == GGML_TYPE_Q6_K) {
        gp100_mmvq_q6_K_nc<R, NC><<<nblocks, 128, 0, stream>>>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst);
    } else if constexpr (type == GGML_TYPE_Q3_K) {
        gp100_mmvq_q3_K_nc<R, NC><<<nblocks, 128, 0, stream>>>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst);
    } else if constexpr (type == GGML_TYPE_Q8_0) {
        // large matrices only (the support gate keeps short ones on the generic kernel), 4 rows per warp
        // (in situ at 4 columns: R=1 0.133, R=2 0.122, R=4 0.085 ms)
        gp100_mmvq_b32_nc<type, 4, 1, NC><<<(nrows + 15) / 16, 128, 0, stream>>>(W, y, ys, dst, nrows, nsb, stride_row, stride_dst);
    } else if constexpr (type == GGML_TYPE_IQ4_XS) {
        gp100_mmvq_iq4_xs_nc<R, NC><<<nblocks, 128, 0, stream>>>(W, y, ys, dst, nrows, nsb, stride_row, stride_dst);
    } else {
        gp100_mmvq_kq_nc<type, R, NC><<<nblocks, 128, 0, stream>>>(W, y, ys, dst, nrows, nsb, stride_row, stride_dst);
    }
}

template <ggml_type type>
static void gp100_dispatch_nc_t(const void * W, const half * y, const float2 * ys, const float * s16, float * dst, const int nrows, const int nsb,
                                const int stride_row, const int ncols, const int stride_dst, cudaStream_t stream) {
    switch (ncols) {
        case 2: gp100_launch_nc<type, 2>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        case 3: gp100_launch_nc<type, 3>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        case 4: gp100_launch_nc<type, 4>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        case 5: gp100_launch_nc<type, 5>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        case 6: gp100_launch_nc<type, 6>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        case 7: gp100_launch_nc<type, 7>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        case 8: gp100_launch_nc<type, 8>(W, y, ys, s16, dst, nrows, nsb, stride_row, stride_dst, stream); break;
        default: GGML_ABORT("GP100 multi-column MMVQ supports 2..8 columns");
    }
}

static void gp100_dispatch_nc(const ggml_type type, const void * W, const half * y, const float2 * ys, const float * s16, float * dst, const int nrows,
                              const int nsb, const int stride_row, const int ncols, const int stride_dst, cudaStream_t stream) {
    switch (type) {
        case GGML_TYPE_Q4_K: gp100_dispatch_nc_t<GGML_TYPE_Q4_K>(W, y, ys, s16, dst, nrows, nsb, stride_row, ncols, stride_dst, stream); break;
        case GGML_TYPE_Q5_K: gp100_dispatch_nc_t<GGML_TYPE_Q5_K>(W, y, ys, s16, dst, nrows, nsb, stride_row, ncols, stride_dst, stream); break;
        case GGML_TYPE_IQ4_XS: gp100_dispatch_nc_t<GGML_TYPE_IQ4_XS>(W, y, ys, s16, dst, nrows, nsb, stride_row, ncols, stride_dst, stream); break;
        case GGML_TYPE_Q6_K: gp100_dispatch_nc_t<GGML_TYPE_Q6_K>(W, y, ys, s16, dst, nrows, nsb, stride_row, ncols, stride_dst, stream); break;
        case GGML_TYPE_Q3_K: gp100_dispatch_nc_t<GGML_TYPE_Q3_K>(W, y, ys, s16, dst, nrows, nsb, stride_row, ncols, stride_dst, stream); break;
        case GGML_TYPE_Q8_0: gp100_dispatch_nc_t<GGML_TYPE_Q8_0>(W, y, ys, s16, dst, nrows, nsb, stride_row, ncols, stride_dst, stream); break;
        default: GGML_ABORT("no GP100 multi-column kernel for this type");
    }
}

// Several matmuls in a row often read the same activations (qkv, ssm_alpha and ssm_beta; the four attention
// projections; ffn gate and up when they are not fused). The converted activations are kept in a persistent
// per-(device, stream) buffer and reused when the next matmul has the same src1 tensor, data pointer and K
// within the same graph evaluation: between a tensor's producer and its last consumer its data cannot change.
static constexpr int64_t GP100_ACT_CACHE_MAX_K = 8 * 17408; // up to 8 columns of the widest K in this model
static constexpr size_t  GP100_OFF_YS  = GGML_PAD(GP100_ACT_CACHE_MAX_K * sizeof(half), 256);
static constexpr size_t  GP100_OFF_S16 = GP100_OFF_YS + GGML_PAD(GP100_ACT_CACHE_MAX_K / 32 * sizeof(float2), 256);
static constexpr size_t  GP100_ACT_BYTES = GP100_OFF_S16 + GP100_ACT_CACHE_MAX_K / 16 * sizeof(float);

static ggml_cuda_gp100_act_cache & gp100_cache(ggml_backend_cuda_context & ctx) {
    ggml_cuda_gp100_act_cache & c = ctx.gp100_act_cache[ctx.curr_stream_no];
    if (c.buf == nullptr) {
        CUDA_CHECK(cudaMalloc(&c.buf, GP100_ACT_BYTES));
    }
    return c;
}

static bool gp100_cache_enabled() {
    static const bool no_cache = getenv("GGML_CUDA_GP100_NO_ACT_CACHE") != nullptr;
    return !no_cache;
}

// the tensor that holds the data: src1 itself or the source of a view or reshape
static const ggml_tensor * gp100_act_key(const ggml_tensor * src1) {
    return (src1->op == GGML_OP_VIEW || src1->op == GGML_OP_RESHAPE) && src1->view_src != nullptr && src1->view_offs == 0 ? src1->view_src : src1;
}

struct gp100_act {
    half   * y;
    float2 * ys;
    float  * s16;
};

// the fp16 activations of src1, from the cache if the last conversion was the same
static gp100_act gp100_get_act(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_cuda_pool_alloc<char> & tmp) {
    const int64_t K     = src1->ne[0];
    const int     ncols = gp100_ncols(src1);
    const int     nb32  = K / 32;

    const ggml_tensor * key = gp100_act_key(src1);
    char * base;
    size_t off_ys  = GP100_OFF_YS;
    size_t off_s16 = GP100_OFF_S16;
    bool   hit = false;
    if (gp100_cache_enabled() && K * ncols <= GP100_ACT_CACHE_MAX_K) {
        ggml_cuda_gp100_act_cache & c = gp100_cache(ctx);
        hit = c.src1 == key && c.data == src1->data && c.K == K && c.ncols == ncols && c.epoch == ctx.graph_epoch;
        c.src1 = key; c.data = src1->data; c.K = K; c.ncols = ncols; c.epoch = ctx.graph_epoch;
        base = c.buf;
    } else {
        // sized for THIS matmul: a fixed GP100_ACT_BYTES overflows once K * ncols > GP100_ACT_CACHE_MAX_K
        // (e.g. a DFlash drafter's fc, K = 25600, at 6+ columns)
        const int64_t n = std::max<int64_t>(K * ncols, GP100_ACT_CACHE_MAX_K);
        off_ys  = GGML_PAD(n * sizeof(half), 256);
        off_s16 = off_ys + GGML_PAD(n / 32 * sizeof(float2), 256);
        base = tmp.alloc(off_s16 + n / 16 * sizeof(float));
    }
    half   * y   = (half   *) base;
    float2 * ys  = (float2 *) (base + off_ys);
    float  * s16 = (float  *) (base + off_s16);
    if (!hit) {
        const int nblk = nb32 * ncols;
        gp100_prep_act<<<(nblk + 3) / 4, 128, 0, ctx.stream()>>>((const float *) src1->data, y, ys, s16, nblk, nb32, gp100_col_stride(src1));
    }
    return { y, ys, s16 };
}

void ggml_cuda_gp100_mmvq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                          const ggml_cuda_mm_fusion_args_host * fusion) {
    cudaStream_t stream = ctx.stream();
    const int64_t K     = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    const int     ncols = gp100_ncols(src1);

    ggml_cuda_pool_alloc<char> tmp(ctx.pool());
    const auto [y, ys, s16] = gp100_get_act(ctx, src1, tmp);

    if (ncols <= 4 && !fusion && gp100_is_q8_0_short(src0)) {
        if (K == 128) {
            gp100_dispatch_q8_0_short<4>(src0, y, ys, (float *) dst->data, ncols, gp100_col_stride(dst), stream);
        } else {
            gp100_dispatch_q8_0_short<8>(src0, y, ys, (float *) dst->data, ncols, gp100_col_stride(dst), stream);
        }
        return;
    }

    const int nsb        = K / QK_K;
    const int stride_row = src0->nb[1] / ggml_type_size(src0->type);
    if (ncols > 1) {
        gp100_dispatch_nc(src0->type, src0->data, y, ys, s16, (float *) dst->data, nrows, nsb, stride_row, ncols, gp100_col_stride(dst), stream);
    } else if (fusion) {
        gp100_dispatch<true >(src0->type, src0->data, fusion->gate->data, y, ys, s16, (float *) dst->data, nrows, nsb, stride_row, stream);
    } else {
        gp100_dispatch<false>(src0->type, src0->data, nullptr,            y, ys, s16, (float *) dst->data, nrows, nsb, stride_row, stream);
    }
}

// routed experts of a few tokens, one slot (token, used expert) per blockIdx.y
struct gp100_moe_ids {
    const int32_t * ids;
    int             stride; // of the tokens
    int             neu;    // used experts per token
    int             offset; // first local expert
    int             n_exp;  // local experts
    const int32_t * map;    // slot -> local expert or -1 if there are replicas, the experts [n_exp, 2*n_exp) are in the replica

    // the local index of the expert of a slot, or -1
    __device__ __forceinline__ int local(const int slot) const {
        if (map != nullptr) {
            return map[slot];
        }
        const int gid = ids[(slot / neu) * stride + slot % neu];
        const int e   = gid - offset;
        return gid >= 0 && e >= 0 && e < n_exp ? e : -1;
    }
};

// One thread. Device d can take slots with experts of the ranges d and d + 1, all the devices find the same balance.
static __global__ void gp100_moe_assign(const gp100_moe_ids m, const int nslots, const int n_dev, int32_t * __restrict__ map) {
    const int dev = m.offset / m.n_exp;
    int load[GGML_CUDA_MAX_DEVICES];
    for (int r = 0; r < n_dev; r++) {
        load[r] = 0;
    }
    int total = 0;
    for (int s = 0; s < nslots; s++) {
        const int gid = m.ids[(s / m.neu) * m.stride + s % m.neu];
        if (gid >= 0 && gid < n_dev*m.n_exp) {
            load[gid / m.n_exp]++;
            total++;
        }
    }
    // range r gives x_r slots to device r - 1: x_(r+1) = x_r + total/n_dev - load_r, the smallest x is 0. In units of 1/n_dev slot
    int x = 0, xmin = 0, give[2] = { 0, 0 };
    for (int r = 0; r < n_dev; r++) {
        if (r == dev) {
            give[0] = x;
        }
        if (r == (dev + 1) % n_dev) {
            give[1] = x;
        }
        xmin = min(xmin, x);
        x += total - n_dev*load[r];
    }
    int given[2] = { 0, 0 };
    for (int s = 0; s < nslots; s++) {
        const int gid = m.ids[(s / m.neu) * m.stride + s % m.neu];
        int e = -1;
        if (gid >= 0 && gid < n_dev*m.n_exp) {
            const int k = (gid / m.n_exp - dev + n_dev) % n_dev;
            if (k < 2) {
                const bool moved = (2*given[k] + 1)*n_dev <= 2*(give[k] - xmin);
                given[k] += moved;
                if (moved == (k == 1)) {
                    e = k*m.n_exp + gid % m.n_exp;
                }
            }
        }
        map[s] = e;
    }
}

// act_per_slot: the activations are one column per slot, not per token
template <ggml_type type, int R, bool GLU>
static __global__ void __launch_bounds__(128) gp100_moe_mm(
        const char * __restrict__ vW0, const char * __restrict__ vG0, const char * __restrict__ vW1, const char * __restrict__ vG1,
        const half * __restrict__ y, const float2 * __restrict__ ys, const float * __restrict__ s16,
        float * __restrict__ dst, const int nrows, const int nsb, const int stride_row, const int64_t nb2, const bool act_per_slot, const gp100_moe_ids m) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    const int slot = blockIdx.y;
    int e = m.local(slot);
    if (e < 0) {
        return;
    }
    const bool rep = e >= m.n_exp;
    e -= rep ? m.n_exp : 0;
    const char * vW = rep ? vW1 : vW0;
    const char * vG = rep ? vG1 : vG0;
    const int64_t K = nsb * QK_K;
    const int64_t c = act_per_slot ? slot : slot / m.neu;
    if constexpr (type == GGML_TYPE_Q6_K) {
        gp100_mmvq_q6_K_body<R, GLU>(vW + e*nb2, vG + e*nb2, y + c*K, ys + c*(K/32), s16 + c*(K/16), dst + (int64_t) slot*nrows, nrows, nsb, stride_row);
    } else {
        gp100_mmvq_kq_body<type, R, GLU>(vW + e*nb2, vG + e*nb2, y + c*K, ys + c*(K/32), s16 + c*(K/16), dst + (int64_t) slot*nrows, nrows, nsb, stride_row);
    }
#else
    GGML_UNUSED_VARS(vW0, vG0, vW1, vG1, y, ys, s16, dst, nrows, nsb, stride_row, nb2, act_per_slot, m);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

// D[t][i] = sum over the local slots of token t of S[slot][i] times the weight of the slot
static __global__ void gp100_moe_reduce(const float * __restrict__ S, const float * __restrict__ w, float * __restrict__ D, const int M, const gp100_moe_ids m) {
    const int64_t t = blockIdx.y;
    const int     i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) {
        return;
    }
    float sum = 0.0f;
    for (int s = t*m.neu; s < (t + 1)*m.neu; s++) {
        if (m.local(s) >= 0) {
            sum += S[(int64_t) s*M + i]*w[s];
        }
    }
    D[t*M + i] = sum;
}

template <int R, bool GLU>
static void gp100_moe_launch(const ggml_tensor * mmW, const ggml_tensor * mmG, const gp100_act & x, float * dst, const bool act_per_slot,
                             const gp100_moe_ids & m, const int nslots, cudaStream_t stream) {
    const ggml_tensor * W = mmW->src[0];
    const int  nrows = W->ne[1];
    const int  nsb   = W->ne[0] / QK_K;
    const int  sr    = W->nb[1] / ggml_type_size(W->type);
    const dim3 grid((nrows + 4*R - 1) / (4*R), nslots);
    const char * w = (const char *) W->data;
    const char * g = mmG ? (const char *) mmG->src[0]->data : nullptr;
    const bool replica = m.map != nullptr;
    const char * w1 = replica ? (const char *) mmW->src[GGML_MUL_MAT_ID_SRC_EXPERT_REPLICA]->data : nullptr;
    const char * g1 = replica && mmG ? (const char *) mmG->src[GGML_MUL_MAT_ID_SRC_EXPERT_REPLICA]->data : nullptr;
    switch (W->type) {
        case GGML_TYPE_Q4_K: gp100_moe_mm<GGML_TYPE_Q4_K, R, GLU><<<grid, 128, 0, stream>>>(w, g, w1, g1, x.y, x.ys, x.s16, dst, nrows, nsb, sr, W->nb[2], act_per_slot, m); break;
        case GGML_TYPE_Q5_K: gp100_moe_mm<GGML_TYPE_Q5_K, R, GLU><<<grid, 128, 0, stream>>>(w, g, w1, g1, x.y, x.ys, x.s16, dst, nrows, nsb, sr, W->nb[2], act_per_slot, m); break;
        case GGML_TYPE_Q6_K: gp100_moe_mm<GGML_TYPE_Q6_K, R, GLU><<<grid, 128, 0, stream>>>(w, g, w1, g1, x.y, x.ys, x.s16, dst, nrows, nsb, sr, W->nb[2], act_per_slot, m); break;
        default: GGML_ABORT("unsupported type");
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_gp100_moe(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * down,
                         const ggml_tensor * weights, float * dst, const bool replica) {
    cudaStream_t stream = ctx.stream();
    const ggml_tensor * ids = up->src[2];
    const int neu    = ids->ne[0];
    const int nslots = neu * ids->ne[1];
    const int n_ff   = up->src[0]->ne[1];
    const int n_embd = down->src[0]->ne[1];
    const bool split = ggml_get_op_params_i32(up, GGML_MUL_MAT_ID_PARAM_EXPERT_SPLIT) != 0;
    gp100_moe_ids m = { (const int32_t *) ids->data, (int) (ids->nb[1] / sizeof(int32_t)), neu,
        split ? ggml_get_op_params_i32(up, GGML_MUL_MAT_ID_PARAM_EXPERT_OFFSET) : 0, (int) up->src[0]->ne[2], nullptr };

    ggml_cuda_pool_alloc<int32_t> map(ctx.pool());
    if (replica) {
        map.alloc(nslots);
        gp100_moe_assign<<<1, 1, 0, stream>>>(m, nslots, ggml_get_op_params_i32(up, GGML_MUL_MAT_ID_PARAM_EXPERT_NDEV), map.get());
        m.map = map.get();
    }

    ggml_cuda_pool_alloc<char> tmp(ctx.pool());
    const gp100_act x = gp100_get_act(ctx, up->src[1], tmp);

    // the elided nodes are in pool buffers: the graph allocator may give their memory to another tensor
    const int64_t nh      = (int64_t) nslots * n_ff;
    const size_t  off_ys  = GGML_PAD(nh * sizeof(half), 256);
    const size_t  off_s16 = off_ys + GGML_PAD(nh / 32 * sizeof(float2), 256);
    ggml_cuda_pool_alloc<float> h(ctx.pool(), nh);
    ggml_cuda_pool_alloc<char>  hbuf(ctx.pool(), off_s16 + nh / 16 * sizeof(float));
    ggml_cuda_pool_alloc<float> d(ctx.pool(), (int64_t) nslots * n_embd);
    char * base = hbuf.get();
    const gp100_act a = { (half *) base, (float2 *) (base + off_ys), (float *) (base + off_s16) };

    gp100_moe_launch<1, true>(up, gate, x, h.get(), false, m, nslots, stream);

    // the slots without a local expert are converted too, nothing reads them
    gp100_prep_act<<<(nh / 32 + 3) / 4, 128, 0, stream>>>(h.get(), a.y, a.ys, a.s16, nh / 32, n_ff / 32, n_ff);

    gp100_moe_launch<4, false>(down, nullptr, a, d.get(), true, m, nslots, stream);

    const dim3 grid((n_embd + 255) / 256, ids->ne[1]);
    gp100_moe_reduce<<<grid, 256, 0, stream>>>(d.get(), (const float *) weights->data, dst, n_embd, m);
    CUDA_CHECK(cudaGetLastError());
}

// RMS_NORM * weight of rows that a matmul reads, also writes the fp16 activations of gp100_prep_act
// a matmul column is one or more rows, all buffers are contiguous; w has nrows_w rows
// one block per row if x and out share the memory, else each block sums the full row and writes its part
static __global__ void gp100_rms_norm_mul_prep(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out,
                                               half * __restrict__ y, float2 * __restrict__ ys, float * __restrict__ s16,
                                               const int K, const float eps, const int nrows_w) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    __shared__ float red[8];
    x   += (int64_t) blockIdx.y * K;
    w   += (int64_t) (blockIdx.y % nrows_w) * K;
    out += (int64_t) blockIdx.y * K;
    y   += (int64_t) blockIdx.y * K;
    ys  += blockIdx.y * (K / 32);
    s16 += blockIdx.y * (K / 16);
    const float4 * x4 = (const float4 *) x;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < K / 4; i += blockDim.x) {
        const float4 v = x4[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFF, ss, o);
    }
    const int nwarps = blockDim.x / WARP_SIZE;
    if (threadIdx.x % WARP_SIZE == 0) {
        red[threadIdx.x / WARP_SIZE] = ss;
    }
    __syncthreads();
    ss = 0.0f;
    for (int i = 0; i < nwarps; i++) {
        ss += red[i];
    }
    const float scale = 1.0f / sqrtf(ss / K + eps);

    const int l = threadIdx.x % WARP_SIZE;
    for (int b = blockIdx.x * nwarps + threadIdx.x / WARP_SIZE; b < K / 32; b += gridDim.x * nwarps) {
        const float v = scale * x[b * 32 + l] * w[b * 32 + l];
        out[b * 32 + l] = v;

        float a = fabsf(v);
        float s = v;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, o));
            s += __shfl_xor_sync(0xFFFFFFFF, s, o);
        }
        if (l % 16 == 0) {
            s16[2 * b + l / 16] = s;
        }
        a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFF, a, 16));
        s += __shfl_xor_sync(0xFFFFFFFF, s, 16);
        int e = 0;
        if (a > 0.0f) {
            frexpf(a, &e);
        }
        const int k = 15 - e;
        y[b * 32 + l] = __float2half_rn(ldexpf(v, k));
        if (l == 0) {
            ys[b] = make_float2(ldexpf(1.0f, 24 - k), s);
        }
    }
#else
    GGML_UNUSED_VARS(x, w, out, y, ys, s16, K, eps, nrows_w);
    NO_DEVICE_CODE;
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
}

bool ggml_cuda_gp100_rms_norm_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * rms_norm, ggml_tensor * mul, const ggml_tensor * src1) {
    static const bool disabled = getenv("GGML_CUDA_GP100_NO_NORM_FUSION") != nullptr;
    if (disabled || ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_PASCAL || !gp100_cache_enabled()) {
        return false;
    }
    const ggml_tensor * x = rms_norm->src[0];
    const ggml_tensor * w = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
    const int64_t K     = x->ne[0];
    const int64_t nrows = ggml_nrows(x);
    const int64_t ncols = ggml_nelements(x) / src1->ne[0];
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || !ggml_are_same_shape(x, mul) ||
        w->ne[0] != K || (w->ne[1] != 1 && w->ne[1] != x->ne[1]) || w->ne[2] != 1 || w->ne[3] != 1 ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(mul) || (uintptr_t) x->data % 16 != 0 ||
        ncols > MMVQ_MAX_BATCH_SIZE || K % QK_K != 0 || K * nrows > GP100_ACT_CACHE_MAX_K ||
        gp100_act_key(src1) != gp100_act_key(mul) || src1->data != mul->data || ggml_nelements(src1) != ggml_nelements(mul) ||
        !ggml_is_contiguous(src1) || gp100_ncols(src1) != ncols) {
        return false;
    }
    const char * x0 = (const char *) x->data;
    const char * d0 = (const char *) mul->data;
    const bool overlap = x0 < d0 + ggml_nbytes(mul) && d0 < x0 + ggml_nbytes(x);
    if (overlap && x0 != d0) {
        return false;
    }
    float eps;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    ggml_cuda_gp100_act_cache & c = gp100_cache(ctx);
    const int  nthreads = overlap ? 256 : 128;
    const dim3 grid(overlap ? 1 : (K / 32 + 3) / 4, nrows);
    gp100_rms_norm_mul_prep<<<grid, nthreads, 0, ctx.stream()>>>((const float *) x->data, (const float *) w->data, (float *) mul->data,
        (half *) c.buf, (float2 *) (c.buf + GP100_OFF_YS), (float *) (c.buf + GP100_OFF_S16), K, eps, w->ne[1]);
    CUDA_CHECK(cudaGetLastError());
    c.src1 = gp100_act_key(src1); c.data = src1->data; c.K = src1->ne[0]; c.ncols = ncols; c.epoch = ctx.graph_epoch;
    return true;
}

// F32 or BF16 matrix times F32 columns (blockIdx.y), in chunks of 8 elements
// KS warps share a row: 4 for few rows, else 1
template <typename T, int KS>
static __global__ void gp100_mmv_fp(const char * __restrict__ W, const float * __restrict__ x, float * __restrict__ dst,
                                    const int nrows, const int nchunks, const size_t nb1, const int64_t stride_x, const int64_t stride_dst) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    const int row  = blockIdx.x * (4 / KS) + warp / KS;
    x += blockIdx.y * stride_x;

    float sum = 0.0f;
    if (row < nrows) {
        const uint4 * w = (const uint4 *) (W + row * nb1);
        constexpr int step = KS * WARP_SIZE;
        for (int i0 = (warp % KS) * WARP_SIZE + lane; i0 < nchunks; i0 += 4 * step) {
            constexpr int NW = sizeof(T) / 2; // uint4 per chunk
            uint4  wv[4][NW];
            float4 xv[4][2];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int c = min(i0 + j * step, nchunks - 1);
#pragma unroll
                for (int k = 0; k < NW; k++) {
                    wv[j][k] = w[c * NW + k];
                }
                xv[j][0] = ((const float4 *) x)[2 * c + 0];
                xv[j][1] = ((const float4 *) x)[2 * c + 1];
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float * xf = (const float *) xv[j];
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    if constexpr (std::is_same_v<T, float>) {
                        s += ((const float *) wv[j])[k] * xf[k];
                    } else {
                        const uint32_t u = ((const uint32_t *) wv[j])[k / 2];
                        s += __uint_as_float(k % 2 ? u & 0xFFFF0000u : u << 16) * xf[k];
                    }
                }
                if (i0 + j * step < nchunks) {
                    sum += s;
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, o);
        }
    }
    dst += blockIdx.y * stride_dst;
    if constexpr (KS > 1) {
        __shared__ float red[4 / KS + 1][KS];
        if (lane == 0) {
            red[warp / KS][warp % KS] = sum;
        }
        __syncthreads();
        if (lane == 0 && warp % KS == 0 && row < nrows) {
            sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KS; k++) {
                sum += red[warp / KS][k];
            }
            dst[row] = sum;
        }
    } else if (lane == 0 && row < nrows) {
        dst[row] = sum;
    }
}

bool ggml_cuda_gp100_mmv_fp(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    static const bool disabled = getenv("GGML_CUDA_GP100_NO_MMV_FP") != nullptr;
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    if (disabled || ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_PASCAL || (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_BF16) ||
        src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src1->ne[0] != K || dst->ne[0] != M || dst->ne[1] != N ||
        ggml_nrows(src0) != M || ggml_nrows(src1) != N || ggml_nrows(dst) != N || K < 512 || K % 8 != 0 || K > INT_MAX / 2 || M > 65535 || N > MMVQ_MAX_BATCH_SIZE ||
        src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
        src0->nb[1] % 16 != 0 || src1->nb[1] % 16 != 0 || (uintptr_t) src0->data % 16 != 0 || (uintptr_t) src1->data % 16 != 0) {
        return false;
    }
    auto launch = [&](auto type) {
        using T = decltype(type);
        const int64_t sx = src1->nb[1] / sizeof(float);
        const int64_t sd = dst->nb[1] / sizeof(float);
        if (M < 64) {
            gp100_mmv_fp<T, 4><<<dim3(M, N), 128, 0, ctx.stream()>>>((const char *) src0->data, (const float *) src1->data, (float *) dst->data, M, K / 8, src0->nb[1], sx, sd);
        } else {
            gp100_mmv_fp<T, 1><<<dim3((M + 3) / 4, N), 128, 0, ctx.stream()>>>((const char *) src0->data, (const float *) src1->data, (float *) dst->data, M, K / 8, src0->nb[1], sx, sd);
        }
    };
    if (src0->type == GGML_TYPE_F32) {
        launch(float());
    } else {
        launch(nv_bfloat16());
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
