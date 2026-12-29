#!/bin/bash
# s3.sh <outdir> <round> <configs...>: 27B, tg128 and pp512 of upstream and of the new build
cd ~/p100-opt; . ./g2env.sh; export MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf; O=$1 R=$2; shift 2; mkdir -p results/$O
b(){ t=$1; shift; taskset -c 0-9,11-19 uclampset -m 1024 ./bench.sh $O $t-r$R "$@" -p 512 -n 128 -r 3; }
for c in "$@"; do case $c in
  uT4) b uT4 base 0,1,2,3 "X=0" -sm tensor;; uT2) b uT2 base 0,1 "X=0" -sm tensor;; uT2b) b uT2b base 2,3 "X=0" -sm tensor;; uL4) b uL4 base 0,1,2,3 "X=0" -sm layer;; uL2) b uL2 base 2,3 "X=0" -sm layer;;
  nT4) b nT4 step10 0,1,2,3 "$E0" -sm tensor;; nT4p) b nT4p step10 0,1,2,3 "GGML_CUDA_ALLREDUCE=flat GGML_CUDA_GRAPHS_PRE_VOLTA=1 NCCL_PROTO=Simple" -sm tensor;; nT4l) b nT4l step10 0,1,2,3 "GGML_CUDA_ALLREDUCE=flat GGML_CUDA_GRAPHS_PRE_VOLTA=1 NCCL_PROTO=LL" -sm tensor;;
esac; done
