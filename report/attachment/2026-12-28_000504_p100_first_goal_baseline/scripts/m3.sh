#!/bin/bash
cd ~/p100-opt; until grep -q M4DONE logs/m4.log; do sleep 2; done
M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
F="NCCL_PROTO=LL GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1"; R=results/prof
rec(){ t=$1 b=$2 g=$3 e=$4; shift 4; env $e CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g nsys profile -f true -t cuda -o $R/$t --stats=false $b/build/bin/llama-bench -m $M -ngl 99 -fa 1 -r 1 "$@" > $R/$t.out 2>&1; }
st(){ for t in "$@"; do nsys stats --force-overwrite true -r cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum --format csv -o $R/$t $R/$t.nsys-rep >> $R/$t.out 2>&1 & done; wait; }
rec L2-tg base 2,3 "" -sm layer -p 0 -n 64
rec L2-pp base 2,3 "" -sm layer -p 512 -n 0
rec T4-tg base 0,1,2,3 "" -sm tensor -p 0 -n 64
rec T4-pp base 0,1,2,3 "" -sm tensor -p 512 -n 0
rec T4-m10-tg m10 0,1,2,3 "$F" -sm tensor -p 0 -n 64
st L2-tg L2-pp T4-tg T4-pp T4-m10-tg
echo PROF2DONE; python3 -I prof.py
echo M3DONE
