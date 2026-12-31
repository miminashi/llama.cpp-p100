#!/bin/bash
# w37.sh: w36 for the 27B model with -ub 3 (the batch of a generation step with 2 draft tokens): small enough for the flat allreduce (at most 64 KiB)
cd ~/p100-opt; . ./g2env.sh; while pgrep -f "^/bin/bash .*/w(2[6789]|3[0123456])\.sh" >/dev/null; do sleep 3; done
REF=results/kldx/w37-ref.kld; export MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf
cool(){ for i in $(seq 900); do [ $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1) -le 65 ] && break; sleep 2; done; }
k(){ cool; ./kldx.sh w37-$1 $2 0,1,2,3 $REF "$3" -ngl 99 -sm tensor -ub 3; }
WRITE=1 k ref ckget "$E0"; k same ckget "$E0"; k nccl ckget "GGML_CUDA_GRAPHS_PRE_VOLTA=1 NCCL_PROTO=Simple LLAMA_SPLIT_EXPERTS=2 LLAMA_SPLIT_ATTN_REPLICAS=1"; k upstream base X=0
rm -f $REF; echo "ALL DONE"
