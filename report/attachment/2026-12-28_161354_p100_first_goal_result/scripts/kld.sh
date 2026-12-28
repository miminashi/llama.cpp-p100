#!/bin/bash
# kld.sh <tag> <build> <gpus> "<env>" <args>: KLD vs the base layer split logits (created on the first call), c=512, 20 chunks
cd ~/p100-opt; T=$1 B=$2 G=$3 E=$4; shift 4; O=results/kld; mkdir -p $O
M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf; W=$HOME/p100-opt/wiki.test.raw; K=$O/base-layer.kld
cool(){ for i in $(seq 100); do [ $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1) -le 60 ] && break; sleep 3; done; }
run(){ b=$1 g=$2 e=$3; shift 3; cool; env $e CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g timeout 900 $b/build/bin/llama-perplexity -m $M -f $W -c 512 -b 512 -ub 512 --chunks 20 -fa 1 -ngl 99 "$@"; }
[ -s $K.ok ] || { run base 2,3 "" -sm layer --kl-divergence-base $K > $O/base-layer.log 2>&1 && echo ok > $K.ok; }
run $B $G "$E" "$@" --kl-divergence-base $K --kl-divergence > $O/$T.log 2>&1; echo "$T rc=$? $(grep -E 'Mean +KLD|Same top|Mean PPL\(Q\)/' $O/$T.log | tr -s ' ' | tr '\n' ' ')"
