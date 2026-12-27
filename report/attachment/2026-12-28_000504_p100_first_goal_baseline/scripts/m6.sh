#!/bin/bash
cd ~/p100-opt; S="--spec-type draft-mtp --spec-draft-n-max"; F="NCCL_PROTO=LL GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1 GGML_CUDA_GRAPHS_PRE_VOLTA=1"
PORT=18081 ./mtp.sh mtpc T2-base-K2 base 2,3 "" -sm tensor $S 2
./bench.sh q4d32c T2-base base 2,3 "" -sm tensor -p 512 -n 128 -r 2 -d 32768
./bench.sh q4d32c T4-base base 0,1,2,3 "" -sm tensor -p 512 -n 128 -r 2 -d 32768
./bench.sh q4ub T4-base base 0,1,2,3 "" -sm tensor -p 4096 -n 0 -ub 512,2048 -r 2
./bench.sh q4ub T4-m10 m10 0,1,2,3 "$F" -sm tensor -p 4096 -n 0 -ub 512,2048 -r 2
echo M6DONE
