# Optimizations for Tesla P100 (Pascal)

English | [日本語](p100-optimizations.ja.md)

This fork makes llama.cpp faster on the Tesla P100 (Pascal, compute capability 6.0). It does not send PRs to upstream.

## Results

All numbers come from one server with 4x Tesla P100-PCIE-16GB. Unless noted, each is the mean of 3 rounds that alternate between the two sides (2026-12-28 to 30). In the table of the first goal, upstream ran first in every round. The work had two goals, so the tables have different baselines. Do not multiply the speedups.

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

The prompt numbers include a change of settings (`-ub 512` to `-ub 1344`). With `-ub 512` on both sides the speedup is 1.17x at 32k and 1.34x at 64k (mean of 2 alternating runs). Generation without MTP did not get faster in this step, and it is 0.6 to 0.9% slower at 32k and 64k. The reason is `-ub 1344`, not the code: with the same `-ub` there is no difference at 64k.

Upstream also gets faster at prompt processing with a larger `-ub`. With `-ub 4096` upstream reached 891 t/s at 32k and 712 t/s at 64k. This fork with the settings above, measured in the same rounds, reached 1483 t/s and 1455 t/s, about 1.7x and 2.0x (mean of 2 runs; the GPU clock dropped in one of the upstream runs, so the ratios are approximate).

### llama-server: chat, compared with upstream

The same 35B model through the chat API (thinking on, temperature 0.7, MTP with 2 draft tokens, at most 2560 tokens per answer). Upstream uses tensor split over 2 GPUs with `-ub 512`, which had the fastest generation of the 14 settings tried. 3 alternating rounds (2026-12-31).

| | Upstream (2 GPUs) | This fork (4 GPUs) | Speedup |
|---|---:|---:|---:|
| Generation, no context | 59.4 t/s | **85.8 t/s** | 1.45x |
| Generation, first question about a 32k document | 56.9 t/s | **83.2 t/s** | 1.46x |
| Generation, next questions | 54.8 t/s | **79.4 t/s** | 1.45x |
| Wait while the 32k document is read | 48.2 s | **22.0 s** | 2.19x |

Each setting was tried once. Upstream reads the document faster with 4 GPUs and a larger `-ub`, but then generates more slowly.

### Dense model: compared with upstream

Qwen3.8-27B (UD-Q4_K_XL) without MTP, tensor split over 4 GPUs on both sides.

| | Upstream | This fork | Speedup |
|---|---:|---:|---:|
| Prompt processing (pp512) | 611 t/s | **754 t/s** | 1.23x |
| Generation (tg128) | 35.4 t/s | **47.2 t/s** | 1.33x |

The prompt speedup only applies to short prompts or `-ub 512`. For a prompt of about 32k with `-ub 4096`, upstream and this fork both reach 618 t/s (mean of 2 runs). The generation speedup does not depend on `-ub`.

With MTP on both sides (2 draft tokens, `-ub 4096`), generation in llama-server is 54.4 -> 76.2 t/s without context (1.40x) and 47.4 -> 65.0 t/s with a context of 32k (1.37x), mean of 3 runs. For upstream, tensor split over 2 to 4 GPUs and layer split over 3 and 4 GPUs were tried, and the fastest one, tensor split over 4 GPUs, is used here.

The same comparison through the chat API (thinking on, temperature 0.7, at most 2560 tokens per answer). The settings are the same, and only this fork also uses `LLAMA_CKPT_TAIL=128` and `--cache-ram 65536`. Mean of 3 alternating rounds (2027-01-01).

| | Upstream | This fork | Speedup |
|---|---:|---:|---:|
| Generation, no context | 46.2 t/s | **66.4 t/s** | 1.44x |
| Generation, first question about a 32k document | 44.6 t/s | **61.1 t/s** | 1.37x |
| Generation, next questions | 41.5 t/s | **56.9 t/s** | 1.37x |
| Wait while the 32k document is read | 56.4 s | 54.8 s | 1.03x |

### Quality

Difference of the output distribution from upstream with layer split (context 512, 20 chunks).

| Model | Configuration | Mean KLD | 99% KLD | Same top token | PPL ratio |
|---|---|---:|---:|---:|---:|
| 35B | upstream, tensor split | 0.0215 | 0.196 | 93.7% | 1.0011 |
| 35B | this fork | 0.0215 | 0.209 | 93.8% | 1.0040 |
| 27B | upstream, tensor split | 0.0044 | 0.0255 | 95.7% | 0.9986 |
| 27B | this fork | 0.0044 | 0.0255 | 95.7% | 0.9986 |

For the 35B model, unmodified upstream shows a difference of the same size when only the order of the computation changes. With only the allreduce for small data switched back to NCCL, the mean KLD is 0.000023 for the 27B model, which is less sensitive to that order (batches of 3 tokens, as in generation).

## How to use

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON \
      -DCMAKE_CUDA_ARCHITECTURES=60 -DGGML_CUDA_NCCL=ON -DNCCL_ROOT=<path to NCCL>
cmake --build build -j

export GGML_CUDA_ALLREDUCE=flat GGML_CUDA_GRAPHS_PRE_VOLTA=1 NCCL_PROTO=Simple \
       LLAMA_SPLIT_EXPERTS=2 LLAMA_SPLIT_ATTN_REPLICAS=1 LLAMA_CKPT_TAIL=128
llama-server -m <model> -ngl 99 -fa on -np 1 -sm tensor -c 131072 -ub 1344 -b 2688 \
             --spec-type draft-mtp --spec-draft-n-max 2 --lazy-mode off
```

| Environment variable | Effect |
|---|---|
| `GGML_CUDA_ALLREDUCE=flat` | Uses a dedicated kernel for the allreduce of small data |
| `GGML_CUDA_GRAPHS_PRE_VOLTA=1` | Uses CUDA graphs on Pascal |
| `LLAMA_SPLIT_EXPERTS=2` | Assigns whole experts to GPUs, with a copy on the next GPU (`1`: no copies) |
| `LLAMA_SPLIT_ATTN_REPLICAS=1` | Keeps copies of the K/V heads so that all GPUs share the attention work |
| `LLAMA_CKPT_TAIL=128` | llama-server also saves its state 132 tokens before the end of the prompt. Another question about the same document then waits less. Off by default |
| `GGML_CUDA_F16_CACHE_MB=<MB>` | Keeps fp16 copies of the weights in free VRAM. For prompt processing of dense models, off by default |

Notes:

- With these settings the 35B model uses about 15.8 GB of VRAM per GPU
- Qwen4-35B-A3B has a 10.7 GiB embedding table, and by default only the needed rows are read from disk. On a slow disk, generation dropped from 94 to 60 t/s. `--lazy-mode off` reads the whole table into memory at startup and prevents this drop. Generation was as fast as with the table already in memory (within 0.6% in 3 comparisons). A start with the file not in memory took about 47 s (measured once)
- The 27B numbers are from llama-bench with `GGML_CUDA_F16_CACHE_MB=10000`, which uses about 15.4 GB per GPU. In llama-server with `-c 131072` it uses 16.3 GB, so almost nothing is left. With 8000 it uses 15.1 GB
- After the 35B model has read a document of 32k, the waits are shorter with the parallel state read (always on) and `LLAMA_CKPT_TAIL=128`: 1.29 -> 0.47 s for another question about the same document, 0.46 -> 0.32 s for the next turn of a chat (mean of 3 runs, short questions). This is compared with this fork before these two changes, not with upstream. The first read of the document (about 21.9 s) does not change. **The 27B model gains more** (`-ub 4096`, with MTP): 8.5 -> 0.84 s for another question and 0.85 -> 0.52 s for the next turn (the first read takes about 53.5 s)
- **To switch between many long documents with the 35B model, add `--cache-ram 65536` too**. In a test with 12 documents of up to about 83k tokens, the full documents read again went from 22 to 0 of 80 returns, and the mean wait from 10.7 to 2.6 s (one run each). It needs 64 GB of free RAM or more. For 4 documents of 32k to 64k the default is enough.
- **To switch between several long documents with the 27B model, add `--cache-ram 65536`**. One document of 32k takes about 3.3 GB of RAM with this model, so the default limit of 8 GB drops the earlier ones. After reading 4 documents of 32k to 64k, going back to one of them takes 4 to 6 s instead of 57 to 135 s (measured twice). It uses up to 64 GB of RAM, so lower the value if you have less. For the 35B model the default is enough in this test (2 to 4 s)
- **For long prompts with the 27B model, use `-ub 4096 -b 8192` without `GGML_CUDA_F16_CACHE_MB`**. A prompt of about 32k runs at 618 t/s with 8.5 GB of VRAM per GPU. With `-ub 512` it is about 517 t/s without the cache and 579 t/s with 8000 MB (15.1 GB). Adding a cache of 4000 MB to `-ub 4096` gives only about 1%. The cache helps with short prompts of a few hundred tokens
- **Use MTP with the 27B model too** (`--spec-type draft-mtp --spec-draft-n-max 2`, for a single user). In this fork, generation without -> with MTP is 47.2 -> 76.2 t/s without context and 44.1 -> 65.0 t/s with a context of 32k (`-ub 4096`, greedy, mean of 3 runs). Prompt processing gets about 5% slower, and VRAM grows from 8.5 to 10.7 GB per GPU
- Generation of the 27B model in llama-server (`-c 131072`), upstream -> this fork: 35.0 -> 47.1 t/s without context (1.35x) and 33.2 -> 44.0 t/s with a context of 32k (1.33x), mean of 3 runs. It is the same with `-ub 4096` and no cache (34.9 -> 47.1 t/s and 33.2 -> 44.1 t/s, mean of 2 runs)
- For MTP, 2 draft tokens (`--spec-draft-n-max 2`) are recommended. With the 35B model, 2 is about 7% faster than 3 with a context of 32k (84.1 against 78.9 t/s). Without context the difference is too small to tell (100.2 against 98.5 t/s). Each comparison uses 48 questions
- With `GGML_CUDA_F16_CACHE_MB` the fp16 weights are made in the warmup at startup. The start takes about 3 s longer, but the prompt processing of the first request (850 tokens) went from 4.38 to 1.67 s (mean of 3 runs). With `--no-warmup` they are made at the first request
- **Turn MTP off for 4 users at the same time** (`-np 4`, without `--spec-type` and `--spec-draft-n-max`). With the 35B model, 4 users together get 79.7 t/s without MTP and 48.6 t/s with it (about 1.6x). For one user MTP is faster, 51.5 against 47.8 t/s. All values include the processing of prompts of about 2k tokens and are the mean of 2 runs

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
| Computes the MoE matrix products in one launch ([figure](#fig-k2)) | Prompt processing 1037 -> 1312 t/s (includes `NCCL_PROTO=Simple`) | `mmid-nodp4a.cu` |
| fp16 matrix-vector products ([source](#sources)) and Q6_K in the batched products ([figure](#fig-k1)) | Prompt processing 1347 -> 1428 t/s | `mmvq-gp100.cu`, `mmid-nodp4a.cu` |
| Computes the MoE with fp16 for a few tokens | Generation 57.6 -> 62.7 t/s | `mmid-nodp4a.cu`, `mmvq-gp100.cu` |
| Fuses norm + activation conversion, and gate / up / GLU | Generation 62.5 -> 65.7 t/s | `fusion.cu`, `mmvq-gp100.cu` |
| Hyper-connections without 64-bit divisions and repeated reads | Prompt processing +2.9% and +1.6% | `dsv4-hc.cu` |
| Sparse attention computes only the selected rows ([figure](#fig-k3)) | Prompt processing (llama-server, `-ub 512`, includes the MTP changes): 1.17x at 32k, 1.34x at 64k | `fattn-tile.cuh`, `fattn.cu` |
| Keeps transposed fp16 copies of the weights in free VRAM ([figure](#fig-k4)) | 27B prompt processing 606 -> 752 t/s (measured once) | `f16-cache.cu`, `mm.cu` |

### 2. Less waiting, and MTP

| Change | Effect | Main code |
|---|---|---|
| Input uploads do not wait for the GPU ([figure](#fig-l2)) | Generation 66.0 -> 67.0 t/s | `ggml-cuda.cu` |
| Merges the MTP catch-up with the next draft, and computes only K and V in the MTP layer during the prompt ([figure 1](#fig-l3), [figure 2](#fig-l4)) | Not measured alone | `common/speculative.cpp`, `llama-graph.cpp` |
| Fewer sampling candidates, shorter copies of the split states | One generation cycle 30.1 -> 27.0 ms (measured once) | `common/sampling.cpp`, `ggml-backend-meta.cpp` |
| Constant shape for the MTP drafts, so CUDA graphs are not rebuilt ([figure](#fig-l5)) | One generation cycle 27.8 -> 26.3 ms | `common/speculative.cpp` |

### 3. Sharing work between GPUs

| Change | Effect | Main code |
|---|---|---|
| Dedicated allreduce for small data, expert split, CUDA graphs ([figure](#fig-g1)) | Generation on 4 GPUs 32 -> 56 t/s | `allreduce.cu`, `llama-model.cpp`, `ggml-backend-meta.cpp` |
| Of this, the dedicated allreduce alone | Generation +5% (compared with NCCL and `NCCL_PROTO=LL`), +32% (compared with NCCL and `Simple`) | `allreduce.cu` |
| Copies of experts and K/V heads in free VRAM ([figure 1](#fig-g2), [figure 2](#fig-g3)) | Prompt processing 1422 -> 1500 t/s | `llama-model.cpp`, `ggml-backend-meta.cpp` |
| The allreduce reads 16 bytes at a time with overlapping reads | Generation 67.1 -> 69.3 t/s | `allreduce.cu` |

For bare file names, `ggml-backend-meta.cpp` is in `ggml/src/`, `llama-model.cpp` and `llama-graph.cpp` are in `src/`, and the others are in `ggml/src/ggml-cuda/`.

## How it works

The figures show the ideas. Bars without numbers do not match real times. Orange marks the cost that was removed, or data that is separate for each GPU. Blue marks the work after the change.

### Figures: 1. Compute kernels

<a id="fig-k1"></a>

#### Dot product with fp16

The P100 has no int8 dot product instruction (dp4a), so the original kernel multiplies integers one byte at a time. But one fp16 multiply-add instruction computes 2 products. By only moving bytes, the weights become very small (subnormal) fp16 numbers without any error. The input is converted to fp16 with one scale per 32 values, so it cannot overflow.

![Dot product with fp16](p100-images/k1_fp16_en.svg)

<a id="fig-k2"></a>

#### All experts in one launch

During a prompt, the number of tokens for each expert changes every time. Before, the CPU read the expert numbers and launched a product for each expert. Now the GPU counts them and makes a table of the work. There is no wait for the CPU, and one matrix product needs one launch.

![All experts in one launch](p100-images/k2_one_launch_en.svg)

<a id="fig-k3"></a>

#### Attention over the selected rows only

Some layers of this model select at most 2051 rows of the context for each token. The kernel that the P100 used before read the whole context, and a mask dropped the other rows. The gain grows with the context. For short contexts (below about 4096 rows) the old kernel is still used.

![Attention over the selected rows only](p100-images/k3_sparse_en.svg)

<a id="fig-k4"></a>

#### fp16 copies of the weights in free VRAM

For prompts of dense models, the quantized weights were expanded to fp16 before every cuBLAS product. If the expanded weights stay in VRAM, this step is not needed. If they are also transposed, the cuBLAS product itself is faster.

![fp16 copies of the weights in free VRAM](p100-images/k4_f16_cache_en.svg)

### Figures: 2. Less waiting, and MTP

<a id="fig-l1"></a>

#### Record the steps and replay them

CUDA graphs record a list of kernels and run all of it with one call. They were disabled on Pascal, and `GGML_CUDA_GRAPHS_PRE_VOLTA=1` enables them. The effect is part of the first row of "Sharing work between GPUs".

![Record the steps and replay them](p100-images/l1_graphs_en.svg)

<a id="fig-l2"></a>

#### Input uploads without waiting

Before each decode there are 50 to 70 small uploads, such as positions and masks. The CPU waited for each of them. Now they are copied to a ring buffer in host memory and sent on a separate stream.

![Input uploads without waiting](p100-images/l2_async_input_en.svg)

<a id="fig-l3"></a>

#### The catch-up joins the next draft

After the check, the MTP layer must read the accepted tokens to catch up with the main model. It runs again very soon for the next draft, so it reads them at that time.

![The catch-up joins the next draft](p100-images/l3_catch_up_en.svg)

<a id="fig-l4"></a>

#### The MTP layer while reading a prompt

In the middle of a prompt nobody uses the output of the MTP layer. It computes only K and V (and the keys for the row selection), which the later drafts need.

![The MTP layer while reading a prompt](p100-images/l4_prefill_en.svg)

<a id="fig-l5"></a>

#### A constant shape for the drafts

The number of tokens in a draft step is 1 to 4, depending on how many tokens were accepted. When it changes, the list of steps and the CUDA graphs are made again. With always 4 tokens (K+2) they are reused. The generated text was the same before and after for all 32 questions that were compared.

![A constant shape for the drafts](p100-images/l5_constant_shape_en.svg)

### Figures: 3. Sharing work between GPUs

<a id="fig-g1"></a>

#### Flat AllReduce

The flat AllReduce is an AllReduce for small data (it sums the values of all GPUs and gives every GPU the same result). It helps mainly during generation. Large data still uses the AllReduce of NCCL. For NCCL, `LL` is better for generation and `Simple` for prompts, but only one can be set. With flat for the small data, `Simple` does not slow down the generation.

With tensor split, the values of the 4 GPUs are summed several times in each layer. During generation the data is only a few KB, so the setup takes longer than the transfer. This kernel uses host memory that all GPUs can access and finishes in one step. The sequence numbers show that the values of this call have arrived.

![Flat AllReduce](p100-images/g1_flat_en.svg)

<a id="fig-g2"></a>

#### Assignment and copies of the experts

If every expert is cut into parts, all GPUs work on all experts in use, in many small products. With whole experts there are fewer products, but the GPU with the popular experts gets more work. A GPU that also has the experts of the next GPU can take a part of that work. All GPUs see the same expert numbers and compute the same balance, so no extra communication is needed.

![Assignment and copies of the experts](p100-images/g2_experts_en.svg)

<a id="fig-g3"></a>

#### Sharing the attention over 4 GPUs

Tensor split assigns whole K/V heads. This model has 2 of them, so only 2 of the 4 GPUs computed. With each K/V head on 2 GPUs, the Q heads can be split into 4 parts.

![Sharing the attention over 4 GPUs](p100-images/g3_heads_en.svg)

## Detailed records (Japanese)

- Measurement rules: [PROTOCOL.md](../experiments/p100/PROTOCOL.md). Progress and failed attempts: [STATE.md](../experiments/p100/STATE.md)
- Reports: [first goal](../report/2026-12-28_161354_p100_first_goal_result.md), [second goal](../report/2026-12-29_202439_p100_second_goal_result.md)

## Sources

- The fp16 matrix-vector products are modified code from [qr0n/p100-llama-cpp](https://github.com/qr0n/p100-llama-cpp) (MIT)
- The allreduce, expert split, K/V head copies and merged MTP steps were ported from [llama.cpp-m10](https://github.com/miminashi/llama.cpp-m10)
