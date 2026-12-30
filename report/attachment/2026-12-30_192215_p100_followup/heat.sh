#!/bin/bash
# heat.sh <tag> <seconds> <build> <llama-bench args>: continuous load, stops when a GPU reaches 84 C (slowdown 82, shutdown 85), 1 s log
cd ~/p100-opt; . ./g2env.sh; T=$1 S=$2 B=$3; shift 3; mkdir -p results/heat; M=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf
maxt(){ nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for i in $(seq 900); do t0=$(maxt); [ $t0 -le ${STARTT:-65} ] && break; sleep 2; done
nvidia-smi --query-gpu=timestamp,index,temperature.gpu,clocks.sm,power.draw,utilization.gpu,clocks_throttle_reasons.active --format=csv,noheader,nounits -l 1 > results/heat/$T.csv & L=$!
env $E0 GGML_CUDA_F16_CACHE_MB=8000 CUDA_DEVICE_ORDER=PCI_BUS_ID timeout $S $B/build/bin/llama-bench -m $M -ngl 99 -fa 1 -sm tensor "$@" -r 2000 -o jsonl > results/heat/$T.json 2> results/heat/$T.err & P=$!
trap 'kill $L 2>/dev/null; pkill -P $P 2>/dev/null' EXIT; echo "start $(date +%T)"
while kill -0 $P 2>/dev/null; do t0=$(maxt); [ $t0 -ge 84 ] && { echo "HOT $t0, stopped $(date +%T)"; pkill -P $P; break; }; sleep 1; done
echo "end $(date +%T)"; sleep 90
