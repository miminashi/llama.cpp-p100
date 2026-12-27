#!/bin/bash
cd ~/p100-opt; S="--spec-type draft-mtp --spec-draft-n-max"; R=results/prof; mkdir -p $R
M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
F="NCCL_PROTO=LL GGML_CUDA_ALLREDUCE=flat LLAMA_SPLIT_EXPERTS=1"; G4="$F GGML_CUDA_GRAPHS_PRE_VOLTA=1"
cool(){ for i in $(seq 60); do [ $(nvidia-smi -i $1 --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1) -le 65 ] && break; sleep 3; done; }
rec(){ t=$1 b=$2 g=$3 e=$4; shift 4; cool $g; nvidia-smi -i $g --query-gpu=index,temperature.gpu,clocks.sm,utilization.gpu --format=csv,noheader,nounits -l 1 > $R/$t.smi & s=$!
 env $e CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g nsys profile -f true -t cuda -o $R/$t --stats=false $b/build/bin/llama-bench -m $M -ngl 99 -fa 1 -r 1 "$@" > $R/$t.out 2>&1; kill $s
 awk -F', ' -v t=$t '$4>20{n++;c+=$3;if(!m||$3<m)m=$3;if($2>x)x=$2}END{print "prof",t,"clock avg",c/n,"min",m,"maxT",x}' $R/$t.smi; }
rec T4-tg base 0,1,2,3 "" -sm tensor -p 0 -n 64
rec T4-m10-tg m10 0,1,2,3 "$F" -sm tensor -p 0 -n 64
rec T4-m10-pp m10 0,1,2,3 "$F" -sm tensor -p 512 -n 0
rec L2-tg base 2,3 "" -sm layer -p 0 -n 64
rec L2-pp base 2,3 "" -sm layer -p 512 -n 0
for t in T4-tg T4-m10-tg T4-m10-pp L2-tg L2-pp; do nsys stats --force-overwrite true -r cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum --format csv -o $R/$t $R/$t.nsys-rep >> $R/$t.out 2>&1 & done; wait
echo PROFOK
./mtp.sh mtpc T4-m10-K2 m10 0,1,2,3 "$G4" -sm tensor $S 2
./mtp.sh mtpc T4-base-K2 base 0,1,2,3 "" -sm tensor $S 2
./mtp.sh mtpc L2-base-K2 base 2,3 "" -sm layer $S 2
./mtp.sh mtpc L2-base-K0 base 2,3 "" -sm layer
for t in T4-m10-K2 T4-base-K2 L2-base-K2 L2-base-K0; do awk -F', ' -v t=$t '$2>500{n++;c+=$2;if($2<1150)l++;if($1>x)x=$1}END{print t,"clock avg",c/n,"samples below 1150:",l+0,"/",n,"maxT",x}' results/mtpc/$t.smi; done
./bench.sh q4T2 T2-base base 2,3 "" -sm tensor -p 512 -n 128 -r 3
./bench.sh q4d32c L2-base base 2,3 "" -sm layer -p 512 -n 128 -r 2 -d 32768
./bench.sh q4d32c T4-m10gr m10 0,1,2,3 "$G4" -sm tensor -p 512 -n 128 -r 2 -d 32768
echo M5DONE
