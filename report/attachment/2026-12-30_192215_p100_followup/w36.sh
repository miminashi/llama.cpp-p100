#!/bin/bash
# w36.sh: do the multi GPU paths change the output? Reference: the recommended setting itself. Each run turns one path off. -ub 512 (prompt sized batches) and -ub 4 (generation sized batches, here the flat allreduce is used). c=512, 20 chunks, 35B and 27B
cd ~/p100-opt; . ./g2env.sh; while pgrep -f "^/bin/bash .*/w(2[6789]|3[012345])\.sh" >/dev/null; do sleep 3; done
R=results/kldx; P="GGML_CUDA_GRAPHS_PRE_VOLTA=1 NCCL_PROTO=Simple"; X="LLAMA_SPLIT_EXPERTS=2 LLAMA_SPLIT_ATTN_REPLICAS=1"; FL=GGML_CUDA_ALLREDUCE=flat
cool(){ for i in $(seq 900); do [ $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1) -le 65 ] && break; sleep 2; done; }
k(){ cool; ./kldx.sh w36-$1 $2 0,1,2,3 $REF "$3" -ngl 99 -sm tensor -ub $U; }
for m in m35 m27; do
  if [ $m = m27 ]; then export MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf; else unset MODEL; fi
  for U in 512 4; do REF=$R/w36-$m-ub$U.kld; n=$m-ub$U
    WRITE=1 k $n-ref ckget "$E0"
    k $n-same ckget "$E0"
    k $n-nccl ckget "$P $X"
    k $n-nographs ckget "$FL NCCL_PROTO=Simple $X"
    [ $m = m35 ] && { k $n-experts1 ckget "$FL $P LLAMA_SPLIT_EXPERTS=1 LLAMA_SPLIT_ATTN_REPLICAS=1"; k $n-noexperts ckget "$FL $P LLAMA_SPLIT_ATTN_REPLICAS=1"; }
    k $n-noattn ckget "$FL $P LLAMA_SPLIT_EXPERTS=2"
    k $n-upstream base X=0
    rm -f $REF; done; done; echo "ALL DONE"
