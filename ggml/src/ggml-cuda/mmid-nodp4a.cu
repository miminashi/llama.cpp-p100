#include "mmid-nodp4a.cuh"
#include "common-arch.cuh"
#include "mmvq.cuh"
#include "mmvq-gp100.cuh"

#include <climits>
#include <cstdlib>
#include <cstring>

// The slots (token, used expert) are sorted by expert on the device, and a table of tiles is made: up to 16 columns of one expert.
// A block computes 512 rows of a tile. Every thread keeps the sums of 4 rows x 4, 8 or 16 columns in registers and dequantizes
// its own weights, the columns are read from shared memory. A weight is read once per tile and a column value once per block.
namespace mmid_nodp4a {

constexpr int QK = 256;     // super-block
constexpr int NT = 128;     // threads per block
constexpr int NR = 4;       // rows per thread
constexpr int BM = NT*NR;   // rows per block
constexpr int NC = 16;      // columns per tile

struct tile {
    int32_t expert;
    int32_t col;
    int32_t ncol;
    int32_t pad;
};

// perm: sorted position -> slot, inv: slot -> sorted position or -1, tiles[0].ncol: number of tiles
static __global__ void plan(const int32_t * __restrict__ ids, const int64_t s0, const int64_t s1, const int ne0, const int ne1,
                            const int offset, const int n_exp, int32_t * __restrict__ perm, int32_t * __restrict__ inv, tile * __restrict__ tiles) {
    extern __shared__ int sh[];
    int * count = sh;
    int * pos   = sh + n_exp;

    const int tid = threadIdx.x;
    const int n = ne0*ne1;
    for (int e = tid; e < n_exp; e += blockDim.x) {
        count[e] = 0;
    }
    __syncthreads();
    for (int s = tid; s < n; s += blockDim.x) {
        const int gid = ids[(s / ne0)*s1 + (s % ne0)*s0];
        const int e = gid - offset;
        if (gid >= 0 && e >= 0 && e < n_exp) {
            atomicAdd(&count[e], 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int col = 0;
        int nt  = 0;
        for (int e = 0; e < n_exp; e++) {
            const int c = count[e];
            pos[e] = col;
            for (int i = 0; i < c; i += NC) {
                tiles[1 + nt++] = { e, col + i, min(NC, c - i), 0 };
            }
            col += c;
        }
        tiles[0] = { 0, col, nt, 0 };
    }
    __syncthreads();
    // the order in one expert is not fixed, the value of a column does not depend on it
    for (int s = tid; s < n; s += blockDim.x) {
        const int gid = ids[(s / ne0)*s1 + (s % ne0)*s0];
        const int e = gid - offset;
        int p = -1;
        if (gid >= 0 && e >= 0 && e < n_exp) {
            p = atomicAdd(&pos[e], 1);
            perm[p] = s;
        }
        inv[s] = p;
    }
}

// time of the c columns of one expert in units of a column of a full tile
static __device__ __forceinline__ int cols_cost(const int c) {
    const int r = c % NC;
    return c - r + (r > 8 ? NC : r > 4 ? 9 : r > 0 ? 5 : 0);
}

// The same with the experts of the next device in a replica: device d can take experts of the ranges d and d + 1.
// All the devices see the same ids and find the same balance. The local experts [n_exp, 2*n_exp) are in the replica.
static __global__ void plan_replica(const int32_t * __restrict__ ids, const int64_t s0, const int64_t s1, const int ne0, const int ne1,
                                    const int dev, const int n_dev, const int n_exp, int32_t * __restrict__ perm, int32_t * __restrict__ inv, tile * __restrict__ tiles) {
    extern __shared__ int sh[];
    const int N = n_dev*n_exp;
    int * count = sh;
    int * pos   = sh + N;

    const int tid = threadIdx.x;
    const int n = ne0*ne1;
    for (int e = tid; e < N; e += blockDim.x) {
        count[e] = 0;
        pos[e]   = -1;
    }
    __syncthreads();
    for (int s = tid; s < n; s += blockDim.x) {
        const int gid = ids[(s / ne0)*s1 + (s % ne0)*s0];
        if (gid >= 0 && gid < N) {
            atomicAdd(&count[gid], 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        // range r gives the load x_r to device r - 1: x_(r+1) = x_r + mean - load_r, the smallest x is 0
        int total = 0;
        for (int e = 0; e < N; e++) {
            total += cols_cost(count[e]);
        }
        int x = 0, xmin = 0, xd = 0, xn = 0;
        for (int r = 0; r < n_dev; r++) {
            if (r == dev) {
                xd = x;
            }
            if (r == (dev + 1) % n_dev) {
                xn = x;
            }
            xmin = min(xmin, x);
            int load = 0;
            for (int e = r*n_exp; e < (r + 1)*n_exp; e++) {
                load += cols_cost(count[e]);
            }
            x += total/n_dev - load;
        }

        int col = 0;
        int nt  = 0;
        for (int k = 0; k < 2; k++) {
            const int r = (dev + k) % n_dev;
            const int give = (k == 0 ? xd : xn) - xmin;
            int given = 0;
            for (int i = n_exp - 1; i >= 0; i--) {
                const int e = r*n_exp + i;
                const int c = count[e];
                if (c == 0) {
                    continue;
                }
                const int  w     = cols_cost(c);
                const bool moved = 2*given + w <= 2*give;
                given += moved ? w : 0;
                if (moved != (k == 1)) {
                    continue;
                }
                pos[e] = col;
                for (int j = 0; j < c; j += NC) {
                    tiles[1 + nt++] = { k*n_exp + i, col + j, min(NC, c - j), 0 };
                }
                col += c;
            }
        }
        tiles[0] = { 0, col, nt, 0 };
    }
    __syncthreads();
    for (int s = tid; s < n; s += blockDim.x) {
        const int gid = ids[(s / ne0)*s1 + (s % ne0)*s0];
        int p = -1;
        if (gid >= 0 && gid < N && pos[gid] >= 0) {
            p = atomicAdd(&pos[gid], 1);
            perm[p] = s;
        }
        inv[s] = p;
    }
}

// Q4_K / Q5_K scale and min of sub-block s (0..7) from the three 32-bit words of scales[12]
static __device__ __forceinline__ void k4_scale_min(int s, uint32_t u0, uint32_t u1, uint32_t u2, float & sc, float & m) {
    const int c = s >> 1;
    const uint32_t d  = c < 2 ? (u0 & 0x3F3F3F3Fu) : ((u2 & 0x0F0F0F0Fu) | ((u0 >> 2) & 0x30303030u));
    const uint32_t mm = c < 2 ? (u1 & 0x3F3F3F3Fu) : (((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 >> 2) & 0x30303030u));
    const int b = 16*(c & 1) + 8*(s & 1);
    sc = (float) ((d >> b) & 0xFF);
    m  = (float) ((mm >> b) & 0xFF);
}

// 16 bytes at a 2-byte aligned address, reads up to 8 bytes after them
static __device__ __forceinline__ uint4 load16_a2(const uint8_t * p) {
    const uint2 * a = (const uint2 *) ((uintptr_t) p & ~(uintptr_t) 7);
    const uint32_t o = ((uintptr_t) p & 7)*8;
    const uint2 u0 = __ldg(a), u1 = __ldg(a + 1), u2 = __ldg(a + 2);
    const bool s = o >= 32;
    const uint32_t w0 = s ? u0.y : u0.x, w1 = s ? u1.x : u0.y, w2 = s ? u1.y : u1.x, w3 = s ? u2.x : u1.y, w4 = s ? u2.y : u2.x;
    return make_uint4(__funnelshift_r(w0, w1, o), __funnelshift_r(w1, w2, o), __funnelshift_r(w2, w3, o), __funnelshift_r(w3, w4, o));
}

// H bytes per row and step: the weights 2*HI*j + v + (0..H-1) from the low and 2*HI*j + HI + v + (0..H-1) from the high nibbles
struct q4_K {
    static constexpr int bytes = 144;
    static constexpr int H     = 32;
    static constexpr int HI    = 32;
    static constexpr int QB    = 4;
};
struct q5_K {
    static constexpr int bytes = 176;
    static constexpr int H     = 16;
    static constexpr int HI    = 32;
    static constexpr int QB    = 5;
};
struct q6_K {
    static constexpr int bytes = 210;
    static constexpr int H     = 16;
    static constexpr int HI    = 64;
    static constexpr int QB    = 6;
};

struct args {
    const uint8_t * W;        // experts
    const uint8_t * Wr;       // experts [n_exp, 2*n_exp) or nullptr
    int             n_exp;
    int64_t         nbw1;
    int64_t         nbw2;
    const char    * X;        // columns, sorted if perm == nullptr
    int64_t         nbx1;
    int64_t         nbx2;
    int             nex1;
    const int32_t * perm;
    int             neu;
    const float   * G;        // sorted gate rows for SWIGLU, or nullptr
    char          * D;        // sorted if nbd1 == 0
    int64_t         nbd1;
    int64_t         nbd2;
    int             M;
    int             K;
};

template <typename T, int C>
static __device__ __forceinline__ void run(const args & a, const tile & tl, const int m0, float4 * Xs) {
    constexpr int H  = T::H;
    constexpr int NW = H/4;     // quant words per row and step
    constexpr int NX = 2*H*C/4; // float4 per step
    constexpr int XT = (NX + NT - 1)/NT;
    const int tid = threadIdx.x;

    const uint8_t * Wr[NR];
#pragma unroll
    for (int r = 0; r < NR; r++) {
        Wr[r] = (tl.expert < a.n_exp ? a.W + tl.expert*a.nbw2 : a.Wr + (tl.expert - a.n_exp)*a.nbw2) + (int64_t) min(m0 + tid*NR + r, a.M - 1)*a.nbw1;
    }

    const float * Xc[XT];
#pragma unroll
    for (int i = 0; i < XT; i++) {
        const int c = (tid + i*NT) % C;
        const int p = tl.col + min(c, tl.ncol - 1);
        if (a.perm != nullptr) {
            const int s = a.perm[p];
            Xc[i] = (const float *) (a.X + (s / a.neu)*a.nbx2 + ((s % a.neu) % a.nex1)*a.nbx1);
        } else {
            Xc[i] = (const float *) (a.X + p*a.nbx1);
        }
    }

    float acc[NR][C];
#pragma unroll
    for (int r = 0; r < NR; r++) {
#pragma unroll
        for (int c = 0; c < C; c++) {
            acc[r][c] = 0.0f;
        }
    }

    uint4 hd[NR];
    float d6[T::QB == 6 ? NR : 1];
    const int nstep = a.K/(2*H);
    for (int t = 0; t < nstep; t++) {
        const int sb = t/(QK/(2*H));
        const int ts = t%(QK/(2*H));
        const int j  = ts/(T::HI/H);
        const int v  = (ts%(T::HI/H))*H;

        uint32_t q[NR][NW];
        uint32_t h[NR][T::QB == 4 ? 1 : NW];
#pragma unroll
        for (int r = 0; r < NR; r++) {
            const uint8_t * b = Wr[r] + (int64_t) sb*T::bytes;
            if constexpr (T::QB == 6) {
                if (ts == 0) {
                    hd[r] = load16_a2(b + 192);
                    d6[r] = __half2float(*(const half *) (b + 208));
                }
                const uint4 w = load16_a2(b + 64*j + v);
                const uint4 g = load16_a2(b + 128 + 32*j + v%32);
                const int   s = v < 32 ? 0 : 2;
                q[r][0] = w.x; q[r][1] = w.y; q[r][2] = w.z; q[r][3] = w.w;
                h[r][0] = g.x >> s; h[r][1] = g.y >> s; h[r][2] = g.z >> s; h[r][3] = g.w >> s;
                continue;
            }
            if (ts == 0) {
                hd[r] = __ldg((const uint4 *) b);
            }
#pragma unroll
            for (int i = 0; i < NW/4; i++) {
                const uint4 w = __ldg((const uint4 *) (b + T::bytes - 128 + 32*j + v) + i);
                q[r][4*i] = w.x; q[r][4*i + 1] = w.y; q[r][4*i + 2] = w.z; q[r][4*i + 3] = w.w;
                if constexpr (T::QB == 5) {
                    const uint4 g = __ldg((const uint4 *) (b + 16 + v) + i);
                    h[r][4*i] = g.x >> (2*j); h[r][4*i + 1] = g.y >> (2*j); h[r][4*i + 2] = g.z >> (2*j); h[r][4*i + 3] = g.w >> (2*j);
                }
            }
        }

        float4 x[XT];
#pragma unroll
        for (int i = 0; i < XT; i++) {
            const int kk = ((tid + i*NT)/C)*4;
            if (kk < 2*H) {
                x[i] = __ldg((const float4 *) (Xc[i] + sb*QK + 2*T::HI*j + v + (kk < H ? kk : T::HI + kk - H)));
            }
        }
        __syncthreads();
        // Xs: C consecutive floats per weight index
#pragma unroll
        for (int i = 0; i < XT; i++) {
            const int c = (tid + i*NT)%C, kk = ((tid + i*NT)/C)*4;
            if (kk < 2*H) {
                float * p = (float *) Xs + c;
                p[(kk + 0)*C] = x[i].x; p[(kk + 1)*C] = x[i].y; p[(kk + 2)*C] = x[i].z; p[(kk + 3)*C] = x[i].w;
            }
        }
        __syncthreads();

        // the quant goes to the top mantissa bits of a float in [1, 2), which saves the integer to float conversion
        float d1[NR], c1[NR], d2[NR], c2[NR];
        constexpr float QS = 1 << T::QB;
#pragma unroll
        for (int r = 0; r < NR; r++) {
            if constexpr (T::QB == 6) {
                const uint32_t s1 = j == 0 ? hd[r].x : hd[r].z;
                const uint32_t s2 = j == 0 ? hd[r].y : hd[r].w;
                d1[r] = d6[r]*(float) (int8_t) (s1 >> (v/2))*QS; c1[r] = -1.5f*d1[r]; // f - 1 - 32/64
                d2[r] = d6[r]*(float) (int8_t) (s2 >> (v/2))*QS; c2[r] = -1.5f*d2[r];
                continue;
            }
            float sc, m;
            const float2 dm = __half22float2(*(const __half2 *) &hd[r].x);
            k4_scale_min(2*j,     hd[r].y, hd[r].z, hd[r].w, sc, m); d1[r] = dm.x*sc*QS; c1[r] = -d1[r] - dm.y*m;
            k4_scale_min(2*j + 1, hd[r].y, hd[r].z, hd[r].w, sc, m); d2[r] = dm.x*sc*QS; c2[r] = -d2[r] - dm.y*m;
        }

        const float4 * xp = Xs;
        for (int i = 0; i < NW; i++) {
#pragma unroll
            for (int b = 0; b < 4; b++) {
#pragma unroll
                for (int n = 0; n < 2; n++) {
                    float w[NR];
#pragma unroll
                    for (int r = 0; r < NR; r++) {
                        const int sq = 8*b + 4*n; // first bit of the nibble
                        uint32_t u = 0x3F800000u;
                        if constexpr (T::QB == 4) {
                            u |= (sq <= 19 ? q[r][0] << (sq <= 19 ? 19 - sq : 0) : q[r][0] >> (sq <= 19 ? 0 : sq - 19)) & 0x00780000u;
                        } else if constexpr (T::QB == 6) {
                            u |= (sq <= 17 ? q[r][0] << (sq <= 17 ? 17 - sq : 0) : q[r][0] >> (sq <= 17 ? 0 : sq - 17)) & 0x001E0000u;
                            u |= (sq <= 21 ? h[r][0] << (sq <= 21 ? 21 - sq : 0) : h[r][0] >> (sq <= 21 ? 0 : sq - 21)) & 0x00600000u;
                        } else {
                            u |= (sq <= 18 ? q[r][0] << (sq <= 18 ? 18 - sq : 0) : q[r][0] >> (sq <= 18 ? 0 : sq - 18)) & 0x003C0000u;
                            const int sh = 8*b + n;
                            u |= (sh <= 22 ? h[r][0] << (sh <= 22 ? 22 - sh : 0) : h[r][0] >> (sh <= 22 ? 0 : sh - 22)) & 0x00400000u;
                        }
                        const float f = __uint_as_float(u);
                        w[r] = n == 0 ? fmaf(d1[r], f, c1[r]) : fmaf(d2[r], f, c2[r]);
                    }
#pragma unroll
                    for (int c4 = 0; c4 < C/4; c4++) {
                        const float4 xv = xp[(b + n*H)*(C/4) + c4];
#pragma unroll
                        for (int r = 0; r < NR; r++) {
                            acc[r][4*c4 + 0] = fmaf(w[r], xv.x, acc[r][4*c4 + 0]);
                            acc[r][4*c4 + 1] = fmaf(w[r], xv.y, acc[r][4*c4 + 1]);
                            acc[r][4*c4 + 2] = fmaf(w[r], xv.z, acc[r][4*c4 + 2]);
                            acc[r][4*c4 + 3] = fmaf(w[r], xv.w, acc[r][4*c4 + 3]);
                        }
                    }
                }
            }
            xp += C;
            // next word, a loop index into the register array would put it in local memory
#pragma unroll
            for (int r = 0; r < NR; r++) {
#pragma unroll
                for (int l = 0; l + 1 < NW; l++) {
                    q[r][l] = q[r][l + 1];
                    if constexpr (T::QB != 4) {
                        h[r][l] = h[r][l + 1];
                    }
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < C; c++) {
        if (c >= tl.ncol) {
            break;
        }
        const int p = tl.col + c;
        float * out;
        if (a.nbd1 == 0) {
            out = (float *) a.D + (int64_t) p*a.M;
        } else {
            const int s = a.perm[p];
            out = (float *) (a.D + (s / a.neu)*a.nbd2 + (s % a.neu)*a.nbd1);
        }
#pragma unroll
        for (int r = 0; r < NR; r++) {
            const int m = m0 + tid*NR + r;
            if (m < a.M) {
                float y = acc[r][c];
                if (a.G != nullptr) {
                    const float g = a.G[(int64_t) p*a.M + m];
                    y *= g / (1.0f + expf(-g));
                }
                out[m] = y;
            }
        }
    }
}

template <typename T>
static __global__ void __launch_bounds__(NT) mm(const args a, const tile * __restrict__ tiles) {
    if ((int) blockIdx.y >= tiles[0].ncol) {
        return;
    }
    __shared__ float4 Xs[2*T::H*NC/4];
    const tile tl = tiles[1 + blockIdx.y];
    const int  m0 = blockIdx.x*BM;
    if (tl.ncol > 8) {
        run<T, 16>(a, tl, m0, Xs);
    } else if (tl.ncol > 4) {
        run<T, 8>(a, tl, m0, Xs);
    } else {
        run<T, 4>(a, tl, m0, Xs);
    }
}

// zero the rows of the slots without a local expert
static __global__ void zero_skipped(char * __restrict__ D, const int64_t nb1, const int64_t nb2, const int neu, const int M,
                                    const int32_t * __restrict__ inv) {
    const int s = blockIdx.x;
    if (inv[s] >= 0) {
        return;
    }
    float * d = (float *) (D + (s / neu)*nb2 + (s % neu)*nb1);
    for (int m = threadIdx.x; m < M; m += blockDim.x) {
        d[m] = 0.0f;
    }
}

// D[t][m] = sum over the slots of token t, in the order of the slots, of the sorted row times its weight
static __global__ void reduce(const float * __restrict__ S, const float * __restrict__ w, const int32_t * __restrict__ inv,
                              float * __restrict__ D, const int M, const int neu) {
    const int64_t t = blockIdx.x;
    const int     m = blockIdx.y*blockDim.x + threadIdx.x;
    if (m >= M) {
        return;
    }
    float sum = 0.0f;
    for (int i = 0; i < neu; i++) {
        const int p = inv[t*neu + i];
        if (p >= 0) {
            sum += S[(int64_t) p*M + m]*w[t*neu + i];
        }
    }
    D[t*M + m] = sum;
}

static int type_id(const ggml_tensor * t) {
    return t->type == GGML_TYPE_Q4_K ? 0 : t->type == GGML_TYPE_Q5_K ? 1 : t->type == GGML_TYPE_Q6_K ? 2 : -1;
}

static void launch(const int type, const args & a, const tile * tiles, const int max_tiles, cudaStream_t stream) {
    const dim3 grid((a.M + BM - 1)/BM, max_tiles);
    if (type == 0) {
        mm<q4_K><<<grid, NT, 0, stream>>>(a, tiles);
    } else if (type == 1) {
        mm<q5_K><<<grid, NT, 0, stream>>>(a, tiles);
    } else {
        mm<q6_K><<<grid, NT, 0, stream>>>(a, tiles);
    }
    CUDA_CHECK(cudaGetLastError());
}

struct plan_bufs {
    ggml_cuda_pool_alloc<int32_t> perm;
    ggml_cuda_pool_alloc<int32_t> inv;
    ggml_cuda_pool_alloc<tile>    tiles;
    int                           max_tiles;

    plan_bufs(ggml_backend_cuda_context & ctx, const ggml_tensor * mm, const bool replica = false) {
        const ggml_tensor * ids = mm->src[2];
        const int n_exp = mm->src[0]->ne[2];
        const int n     = ids->ne[0]*ids->ne[1];
        max_tiles = n/NC + (replica ? 2 : 1)*n_exp;
        perm.alloc(ctx.pool(), n);
        inv.alloc(ctx.pool(), n);
        tiles.alloc(ctx.pool(), 1 + max_tiles);
        const int offset = ggml_get_op_params_i32(mm, GGML_MUL_MAT_ID_PARAM_EXPERT_SPLIT) != 0 ?
            ggml_get_op_params_i32(mm, GGML_MUL_MAT_ID_PARAM_EXPERT_OFFSET) : 0;
        if (replica) {
            const int n_dev = ggml_get_op_params_i32(mm, GGML_MUL_MAT_ID_PARAM_EXPERT_NDEV);
            plan_replica<<<1, 256, 2*n_dev*n_exp*sizeof(int), ctx.stream()>>>((const int32_t *) ids->data, ids->nb[0]/sizeof(int32_t),
                ids->nb[1]/sizeof(int32_t), ids->ne[0], ids->ne[1], offset/n_exp, n_dev, n_exp, perm.get(), inv.get(), tiles.get());
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        plan<<<1, 256, 2*n_exp*sizeof(int), ctx.stream()>>>((const int32_t *) ids->data, ids->nb[0]/sizeof(int32_t),
            ids->nb[1]/sizeof(int32_t), ids->ne[0], ids->ne[1], offset, n_exp, perm.get(), inv.get(), tiles.get());
        CUDA_CHECK(cudaGetLastError());
    }
};

static args make_args(const ggml_tensor * mm, const plan_bufs & p, const bool replica = false) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    args a = {};
    a.W    = (const uint8_t *) src0->data;
    a.Wr   = replica ? (const uint8_t *) mm->src[GGML_MUL_MAT_ID_SRC_EXPERT_REPLICA]->data : nullptr;
    a.n_exp = src0->ne[2];
    a.nbw1 = src0->nb[1];
    a.nbw2 = src0->nb[2];
    a.X    = (const char *) src1->data;
    a.nbx1 = src1->nb[1];
    a.nbx2 = src1->nb[2];
    a.nex1 = src1->ne[1];
    a.perm = p.perm.ptr;
    a.neu  = mm->src[2]->ne[0];
    a.D    = (char *) mm->data;
    a.nbd1 = mm->nb[1];
    a.nbd2 = mm->nb[2];
    a.M    = src0->ne[1];
    a.K    = src0->ne[0];
    return a;
}

} // namespace mmid_nodp4a

// few: up to MMVQ_MAX_BATCH_SIZE tokens
static bool ggml_cuda_mmid_nodp4a_ok(const ggml_tensor * dst, const int cc, const bool few) {
    static const bool enabled = getenv("GGML_CUDA_MMID_BATCH") == nullptr || atoi(getenv("GGML_CUDA_MMID_BATCH")) != 0;
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    return enabled && GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_DP4A && mmid_nodp4a::type_id(src0) >= 0 &&
        ggml_get_src_scale(dst, 0) == nullptr && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 &&
        (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) == few && src0->ne[0] % mmid_nodp4a::QK == 0 && src0->ne[1] <= INT_MAX/2 && src0->ne[2] <= 2048 &&
        src0->ne[3] == 1 && src1->ne[3] == 1 && ids->ne[2] == 1 && ids->ne[3] == 1 && ids->ne[0]*ids->ne[1]/mmid_nodp4a::NC + src0->ne[2] <= 65535 && // grid size
        src0->nb[0] == ggml_type_size(src0->type) && src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
        src0->nb[1] % (src0->type == GGML_TYPE_Q6_K ? 2 : 16) == 0 && src0->nb[2] % (src0->type == GGML_TYPE_Q6_K ? 2 : 16) == 0 && src1->nb[1] % 16 == 0 && src1->nb[2] % 16 == 0;
}

bool ggml_cuda_mul_mat_id_nodp4a_ok(const ggml_tensor * dst, const int cc) {
    return ggml_cuda_mmid_nodp4a_ok(dst, cc, /*few =*/ false);
}

static bool ggml_cuda_mmid_aligned(const ggml_tensor * mm) {
    return (uintptr_t) mm->src[0]->data % 16 == 0 && (uintptr_t) mm->src[1]->data % 16 == 0;
}

void ggml_cuda_mul_mat_id_nodp4a(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using namespace mmid_nodp4a;
    GGML_ASSERT(ggml_cuda_mmid_aligned(dst));
    plan_bufs p(ctx, dst);
    const args a = make_args(dst, p);
    zero_skipped<<<dst->ne[1]*dst->ne[2], 128, 0, ctx.stream()>>>(a.D, a.nbd1, a.nbd2, a.neu, a.M, p.inv.get());
    launch(type_id(dst->src[0]), a, p.tiles.get(), p.max_tiles, ctx.stream());
}

static bool ggml_cuda_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    return (const char *) a->data < (const char *) b->data + ggml_nbytes(b) && (const char *) b->data < (const char *) a->data + ggml_nbytes(a);
}

bool ggml_cuda_moe_nodp4a_ok(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const ggml_tensor * down,
                             const ggml_tensor * weights, const ggml_tensor * dst, const int cc) {
    const bool few = up->ne[2] <= MMVQ_MAX_BATCH_SIZE;
    for (const ggml_tensor * mm : { up, gate, down }) {
        if (!ggml_cuda_mmid_nodp4a_ok(mm, cc, few) || !ggml_cuda_mmid_aligned(mm) || mm->src[2] != up->src[2] ||
                memcmp(mm->op_params, up->op_params, sizeof(up->op_params)) != 0) {
            return false;
        }
    }
    if (few) {
        // the kernels of ggml_cuda_gp100_moe
        const ggml_tensor * ids = up->src[2];
        if (cc != GGML_CUDA_CC_PASCAL || up->src[0]->type != gate->src[0]->type || up->src[0]->nb[1] != gate->src[0]->nb[1] ||
                up->src[0]->nb[2] != gate->src[0]->nb[2] || up->src[1]->ne[1] != 1 || up->src[1]->ne[2] != ids->ne[1] ||
                ids->nb[0] != sizeof(int32_t)) {
            return false;
        }
    }
    return ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU && ggml_get_op_params_i32(glu, 1) == 0 && glu->src[0] == gate && glu->src[1] == up &&
        up->src[1] == gate->src[1] && down->src[1] == glu && ggml_are_same_shape(up->src[0], gate->src[0]) &&
        down->src[0]->ne[2] == up->src[0]->ne[2] && ggml_is_contiguous(down) && ggml_is_contiguous(dst) && ggml_is_contiguous(weights);
}

// the same result on all the devices: it depends on shapes only, the meta backend makes the replicas on all the devices or on none
static bool ggml_cuda_moe_has_replicas(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * down) {
    for (const ggml_tensor * mm : { up, gate, down }) {
        const ggml_tensor * rep = mm->src[GGML_MUL_MAT_ID_SRC_EXPERT_REPLICA];
        if (rep == nullptr) {
            return false;
        }
        GGML_ASSERT(ggml_are_same_shape(rep, mm->src[0]) && ggml_are_same_stride(rep, mm->src[0]) && (uintptr_t) rep->data % 16 == 0);
    }
    const int n_dev = ggml_get_op_params_i32(up, GGML_MUL_MAT_ID_PARAM_EXPERT_NDEV);
    return n_dev <= GGML_CUDA_MAX_DEVICES && n_dev*up->src[0]->ne[2] <= 2048;
}

void ggml_cuda_moe_nodp4a(ggml_backend_cuda_context & ctx, const ggml_tensor * up, const ggml_tensor * gate,
                          const ggml_tensor * down, const ggml_tensor * weights, ggml_tensor * dst) {
    using namespace mmid_nodp4a;
    cudaStream_t stream = ctx.stream();

    // the blocks of the last kernel read all of weights and ids while others write the result
    ggml_cuda_pool_alloc<float> buf_out(ctx.pool());
    const bool    tmp_out = ggml_cuda_overlap(dst, weights) || ggml_cuda_overlap(dst, up->src[2]);
    float * const out     = tmp_out ? buf_out.alloc(ggml_nelements(dst)) : (float *) dst->data;
    auto copy_out = [&]() {
        if (tmp_out) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, out, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, stream));
        }
    };

    if (up->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        // the assignment to the replicas takes longer than it saves for a few tokens
        ggml_cuda_gp100_moe(ctx, up, gate, down, weights, out, /*replica =*/ false);
        copy_out();
        return;
    }
    const bool replica = ggml_cuda_moe_has_replicas(up, gate, down);
    plan_bufs p(ctx, up, replica);

    // the sorted rows of the elided nodes are in pool buffers: the graph allocator may give the memory of an input to an elided node
    ggml_cuda_pool_alloc<float> buf_g(ctx.pool(), ggml_nelements(gate));
    ggml_cuda_pool_alloc<float> buf_h(ctx.pool(), ggml_nelements(up));
    ggml_cuda_pool_alloc<float> buf_d(ctx.pool());

    args a = make_args(gate, p, replica);
    a.D    = (char *) buf_g.get();
    a.nbd1 = 0;
    launch(type_id(gate->src[0]), a, p.tiles.get(), p.max_tiles, stream);

    a      = make_args(up, p, replica);
    a.D    = (char *) buf_h.get();
    a.nbd1 = 0;
    a.G    = buf_g.get();
    launch(type_id(up->src[0]), a, p.tiles.get(), p.max_tiles, stream);

    // down is not read by a later node, but the memory can be shared with dst or the inputs of the last kernel
    const bool shared = ggml_cuda_overlap(dst, down) || ggml_cuda_overlap(down, weights) || ggml_cuda_overlap(down, up->src[2]);
    float * sorted = shared ? buf_d.alloc(ggml_nelements(down)) : (float *) down->data;

    a      = make_args(down, p, replica);
    a.X    = (const char *) buf_h.get();
    a.nbx1 = up->src[0]->ne[1]*sizeof(float);
    a.perm = nullptr;
    a.D    = (char *) sorted;
    a.nbd1 = 0;
    launch(type_id(down->src[0]), a, p.tiles.get(), p.max_tiles, stream);

    const dim3 grid(dst->ne[1], (a.M + 255)/256);
    reduce<<<grid, 256, 0, stream>>>(sorted, (const float *) weights->data, p.inv.get(), out, a.M, a.neu);
    CUDA_CHECK(cudaGetLastError());
    copy_out();
}
