# Optimizations for Tesla P100 (Pascal)

English | [日本語](p100-optimizations.ja.md)

This fork makes llama.cpp faster on the Tesla P100 (Pascal, compute capability 6.0). It does not send PRs to upstream.

## Results

All numbers come from one server with 4x Tesla P100-PCIE-16GB. Each is the mean of 3 rounds that alternate between the two sides (2026-12-28 to 29). The work had two goals, so the tables have different baselines. Do not multiply the speedups.

### llama-bench: compared with upstream (first goal)

Qwen4-35B-A3B (MoE, UD-Q4_K_XL). Upstream (`3c13a6e30`) uses its fastest configuration for each metric.

| | Upstream | This fork (4 GPUs) | Speedup |
|---|---:|---:|---:|
| Prompt processing (pp512) | 1031 t/s (4 GPUs) | **1528 t/s** | 1.48x |
| Generation (tg128) | 54.6 t/s (2 GPUs) | **66.7 t/s** | 1.22x |
| Prompt processing at 32k context | 625 t/s (4 GPUs) | **965 t/s** | 1.55x |
| Generation at 32k context | 49.3 t/s (2 GPUs) | **57.8 t/s** | 1.17x |

### llama-server: speed in real use (second goal)

The same model with MTP (K=2). The baseline is the "This fork" build of the table above.

| Context | Generation: before | After | Speedup | Whole prompt: before | After | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| none | 82.8 t/s | **100.0 t/s** | 1.21x | - | - | - |
| 32k | 69.4 t/s | **85.2 t/s** | 1.23x | 1040 t/s | **1484 t/s** | 1.43x |
| 64k | 63.4 t/s | **79.2 t/s** | 1.25x | 893 t/s | **1440 t/s** | 1.61x |

The prompt numbers include a change of settings (`-ub 512` to `-ub 1344`). With `-ub 512` the speedup is about 1.18x at 32k and 1.33x at 64k (measured once). Generation without MTP did not get faster in this step, and it is 0.6 to 0.9% slower at 32k and 64k.

### Dense model: compared with upstream

Qwen3.8-27B (UD-Q4_K_XL) without MTP, tensor split over 4 GPUs on both sides.

| | Upstream | This fork | Speedup |
|---|---:|---:|---:|
| Prompt processing (pp512) | 611 t/s | **754 t/s** | 1.23x |
| Generation (tg128) | 35.4 t/s | **47.2 t/s** | 1.33x |

### Quality

Difference of the output distribution from upstream with layer split (context 512, 20 chunks).

| Model | Configuration | Mean KLD | 99% KLD | Same top token | PPL ratio |
|---|---|---:|---:|---:|---:|
| 35B | upstream, tensor split | 0.0215 | 0.196 | 93.7% | 1.0011 |
| 35B | this fork | 0.0215 | 0.209 | 93.8% | 1.0040 |
| 27B | upstream, tensor split | 0.0044 | 0.0255 | 95.7% | 0.9986 |
| 27B | this fork | 0.0044 | 0.0255 | 95.7% | 0.9986 |

For the 35B model, unmodified upstream shows a difference of the same size when only the order of the computation changes.

## How to use

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON \
      -DCMAKE_CUDA_ARCHITECTURES=60 -DGGML_CUDA_NCCL=ON -DNCCL_ROOT=<path to NCCL>
cmake --build build -j

export GGML_CUDA_ALLREDUCE=flat GGML_CUDA_GRAPHS_PRE_VOLTA=1 NCCL_PROTO=Simple \
       LLAMA_SPLIT_EXPERTS=2 LLAMA_SPLIT_ATTN_REPLICAS=1
llama-server -m <model> -ngl 99 -fa on -np 1 -sm tensor -c 131072 -ub 1344 -b 2688 \
             --spec-type draft-mtp --spec-draft-n-max 2
```

| Environment variable | Effect |
|---|---|
| `GGML_CUDA_ALLREDUCE=flat` | Uses a dedicated kernel for the allreduce of small data |
| `GGML_CUDA_GRAPHS_PRE_VOLTA=1` | Uses CUDA graphs on Pascal |
| `LLAMA_SPLIT_EXPERTS=2` | Assigns whole experts to GPUs, with a copy on the next GPU (`1`: no copies) |
| `LLAMA_SPLIT_ATTN_REPLICAS=1` | Keeps copies of the K/V heads so that all GPUs share the attention work |
| `GGML_CUDA_F16_CACHE_MB=<MB>` | Keeps fp16 copies of the weights in free VRAM. For prompt processing of dense models, off by default |

Notes:

- With these settings the 35B model uses about 15.8 GB of VRAM per GPU
- Qwen4-35B-A3B has a 10.7 GiB embedding table, and by default only the needed rows are read from disk. On a slow disk, generation dropped from 94 to 60 t/s. Load the file into memory first with `cat <gguf> > /dev/null`. `--lazy-mode off` also prevented the drop (measured once)
- The 27B numbers are from llama-bench with `GGML_CUDA_F16_CACHE_MB=10000`, which uses about 15.4 GB per GPU. Use a lower value for long contexts

## Why it was slow

| Limit of the P100 | What happened | What this fork does |
|---|---|---|
| No int8 dot product instruction (dp4a) | Matrix products with quantized weights are slow | Converts the weights to fp16 / fp32 and computes with those |
| CUDA graphs are off by default | The CPU launches every kernel each time | Enables them on Pascal |
| The GPUs are connected only by PCIe | Tensor split waits for the allreduce | Uses a dedicated allreduce kernel for small data |

## List of optimizations

Each effect is the A/B result of that step. The base code differs between steps, so the effects do not multiply to the total. Numbers are for the 35B model if not stated otherwise.

### 1. Compute kernels

| Change | Effect | Main code |
|---|---|---|
| Computes the MoE matrix products in one launch | Prompt processing 1037 -> 1312 t/s (includes `NCCL_PROTO=Simple`) | `mmid-nodp4a.cu` |
| fp16 matrix-vector products ([source](#sources)) and Q6_K in the batched products | Prompt processing 1347 -> 1428 t/s | `mmvq-gp100.cu`, `mmid-nodp4a.cu` |
| Computes the MoE with fp16 for a few tokens | Generation 57.6 -> 62.7 t/s | `mmid-nodp4a.cu`, `mmvq-gp100.cu` |
| Fuses norm + activation conversion, and gate / up / GLU | Generation 62.5 -> 65.7 t/s | `fusion.cu`, `mmvq-gp100.cu` |
| Hyper-connections without 64-bit divisions and repeated reads | Prompt processing +2.9% and +1.6% | `dsv4-hc.cu` |
| Sparse attention computes only the selected rows | Prompt processing (llama-server, `-ub 512`, includes the MTP changes): about 1.18x at 32k, 1.33x at 64k | `fattn-tile.cuh`, `fattn.cu` |
| Keeps transposed fp16 copies of the weights in free VRAM | 27B prompt processing 606 -> 752 t/s (measured once) | `f16-cache.cu`, `mm.cu` |

### 2. Less waiting, and MTP

| Change | Effect | Main code |
|---|---|---|
| Input uploads do not wait for the GPU | Generation 66.0 -> 67.0 t/s | `ggml-cuda.cu` |
| Merges the MTP catch-up with the next draft, and computes only K and V in the MTP layer during the prompt | Not measured alone | `common/speculative.cpp`, `llama-graph.cpp` |
| Fewer sampling candidates, shorter copies of the split states | One generation cycle 30.1 -> 27.0 ms (measured once) | `common/sampling.cpp`, `ggml-backend-meta.cpp` |
| Constant shape for the MTP drafts, so CUDA graphs are not rebuilt | One generation cycle 27.8 -> 26.3 ms | `common/speculative.cpp` |

### 3. Sharing work between GPUs

| Change | Effect | Main code |
|---|---|---|
| Dedicated allreduce for small data, expert split, CUDA graphs | Generation on 4 GPUs 32 -> 56 t/s | `allreduce.cu`, `llama-model.cpp`, `ggml-backend-meta.cpp` |
| Copies of experts and K/V heads in free VRAM | Prompt processing 1422 -> 1500 t/s | `llama-model.cpp`, `ggml-backend-meta.cpp` |
| The allreduce reads 16 bytes at a time with overlapping reads | Generation 67.1 -> 69.3 t/s | `allreduce.cu` |

For bare file names, `ggml-backend-meta.cpp` is in `ggml/src/`, `llama-model.cpp` and `llama-graph.cpp` are in `src/`, and the others are in `ggml/src/ggml-cuda/`.

## Detailed records (Japanese)

- Measurement rules: [PROTOCOL.md](../experiments/p100/PROTOCOL.md). Progress and failed attempts: [STATE.md](../experiments/p100/STATE.md)
- Reports: [first goal](../report/2026-12-28_161354_p100_first_goal_result.md), [second goal](../report/2026-12-29_202439_p100_second_goal_result.md)

## Sources

- The fp16 matrix-vector products are modified code from [qr0n/p100-llama-cpp](https://github.com/qr0n/p100-llama-cpp) (MIT)
- The allreduce, expert split, K/V head copies and merged MTP steps were ported from [llama.cpp-m10](https://github.com/miminashi/llama.cpp-m10)
