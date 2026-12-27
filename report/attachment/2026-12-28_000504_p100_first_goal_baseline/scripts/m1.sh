#!/bin/bash
cd ~/p100-opt; A="-p 512 -n 128 -r 3"; X=q4d0
./bench.sh $X L2-base base 0,1 "" -sm layer $A & ./bench.sh $X L2-m10 m10 2,3 "" -sm layer $A & wait
./bench.sh $X L2-base-swap base 2,3 "" -sm layer $A & ./bench.sh $X L2-m10-swap m10 0,1 "" -sm layer $A & wait
./bench.sh $X L2-m10-graphs m10 0,1 "GGML_CUDA_GRAPHS_PRE_VOLTA=1" -sm layer $A
T="-sm tensor $A"
./bench.sh $X L4-base base 0,1,2,3 "" -sm layer $A
./bench.sh $X T4-base-nccl base 0,1,2,3 "" $T
./bench.sh $X T4-base-ncclLL base 0,1,2,3 "NCCL_PROTO=LL" $T
./bench.sh $X T4-m10-nccl m10 0,1,2,3 "NCCL_PROTO=LL" $T
F="NCCL_PROTO=LL GGML_CUDA_ALLREDUCE=flat"
./bench.sh $X T4-m10-flat m10 0,1,2,3 "$F" $T
./bench.sh $X T4-m10-flat-exp m10 0,1,2,3 "$F LLAMA_SPLIT_EXPERTS=1" $T
./bench.sh $X T4-m10-flat-exp-gr m10 0,1,2,3 "$F LLAMA_SPLIT_EXPERTS=1 GGML_CUDA_GRAPHS_PRE_VOLTA=1" $T
./bench.sh $X T4-m10-all m10 0,1,2,3 "$F LLAMA_SPLIT_EXPERTS=1 GGML_CUDA_GRAPHS_PRE_VOLTA=1 LLAMA_SPLIT_EXPERT_REPLICAS=1 LLAMA_SPLIT_ATTN_REPLICAS=1" $T
echo ALLDONE
