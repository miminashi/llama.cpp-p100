#!/bin/bash
# w16.sh: 27B prompt speed with large ubatches, upstream against the final build, 2 rounds in opposite order, then generation with -ub 2048
cd ~/p100-opt; . ./g2env.sh; mkdir -p results/w16; export WAITN=900 PRE="taskset -c 0-9,11-19" MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf
one(){ local b=$1 c=$2 u=$3 r=$4 p=$5; [ $b = up ] && B=base E="X=0" || { B=f16warm; E="$E0"; [ $c = 0 ] || E="$E0 GGML_CUDA_F16_CACHE_MB=$c"; }
  ./g2srv.sh w16 $b-c$c-u$u-r$r-${p//,/} $B "$E" "-sm tensor -c 131072 -ub $u -b $((u*2))" g2cli.py ${r}q2 $p 2>&1 | grep -vE "CPU clock|^  |Traceback"; }
L="up:0:512 up:0:2048 up:0:4096 new:0:2048 new:8000:2048 new:0:4096 new:4000:4096"
for r in 0 1; do for x in $L; do IFS=: read b c u <<< $x; one $b $c $u $r pp32; done; L=$(echo $L | tr ' ' '\n' | tac | tr '\n' ' '); done
one new 0 2048 0 g0,g32; one new 0 512 0 g0,g32
echo "ALL DONE"
