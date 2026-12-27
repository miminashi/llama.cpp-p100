#!/bin/bash
cd ~/p100-opt; until grep -q ALLDONE logs/m1.log; do sleep 2; done
M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
F="NCCL_PROTO=LL GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1"
# profile: decode only, kernel and API time
prof(){ t=$1 b=$2 g=$3 e=$4; shift 4; env $e CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g nsys profile -q -f true -t cuda -o results/prof/$t --stats=false $b/build/bin/llama-bench -m $M -ngl 99 -fa 1 -r 1 "$@" > results/prof/$t.out 2>&1
 nsys stats -q -r cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum --format csv -o results/prof/$t results/prof/$t.nsys-rep >> results/prof/$t.out 2>&1; grep -E "tg|pp" results/prof/$t.out | tail -2; }
mkdir -p results/prof
prof L2-tg base 0,1 "" -sm layer -p 0 -n 64 & prof L2-pp base 2,3 "" -sm layer -p 512 -n 0 & wait
prof T4-tg base 0,1,2,3 "" -sm tensor -p 0 -n 64
prof T4-pp base 0,1,2,3 "" -sm tensor -p 512 -n 0
prof T4-m10-tg m10 0,1,2,3 "$F" -sm tensor -p 0 -n 64
echo PROFDONE
PORT=18081 ./mtp.sh mtp L2-base-K0 base 0,1 "" -sm layer & PORT=18082 ./mtp.sh mtp L2-base-K2 base 2,3 "" -sm layer --spec-type draft-mtp --spec-draft-n-max 2 & wait
PORT=18081 ./mtp.sh mtp L2-base-K1 base 0,1 "" -sm layer --spec-type draft-mtp --spec-draft-n-max 1 & PORT=18082 ./mtp.sh mtp L2-m10-K2 m10 2,3 "" -sm layer --spec-type draft-mtp --spec-draft-n-max 2 & wait
./mtp.sh mtp T4-base-K2 base 0,1,2,3 "" -sm tensor --spec-type draft-mtp --spec-draft-n-max 2
echo MTPDONE
B="-p 512 -n 128 -r 2 -d 32768"
./bench.sh q4d32 L2-base base 0,1 "" -sm layer $B & ./bench.sh q4d32 L2-m10 m10 2,3 "" -sm layer $B & wait
./bench.sh q4d32 T4-base base 0,1,2,3 "" -sm tensor $B
./bench.sh q4d32 T4-m10 m10 0,1,2,3 "$F" -sm tensor $B
./bench.sh q4ub L2-ub2048 base 0,1 "" -sm layer -p 4096 -n 0 -ub 2048 -r 2 & ./bench.sh q4ub L2-ub1024 base 2,3 "" -sm layer -p 4096 -n 0 -ub 1024 -r 2 & wait
./bench.sh q4ub T4-ub2048 base 0,1,2,3 "" -sm tensor -p 4096 -n 0 -ub 2048 -r 2
echo ALLDONE
