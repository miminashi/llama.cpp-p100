#!/bin/bash
# 10 min continuous load on 4 GPUs, stops at 83 C
cd ~/p100-opt; M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
CUDA_DEVICE_ORDER=PCI_BUS_ID timeout 620 base/build/bin/llama-bench -m $M -ngl 99 -fa 1 -sm tensor -p 2048 -n 128 -r 400 -o jsonl > logs/load.json 2> logs/load.err & P=$!
while kill -0 $P 2>/dev/null; do [ $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1) -ge 83 ] && { echo HOT; kill $P; }; sleep 2; done; echo LOADEND
