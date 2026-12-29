#!/bin/bash
# kldx.sh <tag> <build> <gpus or ""> <reference file> "<env>" <args>: like kld.sh with a free reference and MODEL; WRITE=1 makes the reference
cd ~/p100-opt; T=$1 B=$2 G=$3 K=$4 E=$5; shift 5; O=results/kldx; mkdir -p $O
M=${MODEL:-$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
[ "$WRITE" ] && D="" || D="--kl-divergence"
env $E CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G timeout 1500 $B/build/bin/llama-perplexity -m $M -f wiki.test.raw -c 512 -b 512 --chunks 20 -fa 1 "$@" --kl-divergence-base $K $D > $O/$T.log 2>&1
echo "$T rc=$? $(grep -aE 'Mean +KLD|99.0% +KLD|Same top|Mean PPL\(Q\)/|Final estimate' $O/$T.log | tr -s ' ' | sed 's/.*Mean PPL(Q)/PPL(Q)/' | tr '\n' ' ')"
