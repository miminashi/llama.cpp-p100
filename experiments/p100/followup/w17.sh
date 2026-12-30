#!/bin/bash
# w17.sh: 35B prompt speed (32k, 64k) with large ubatches: upstream, the recommended setting, and the final build without expert copies, 2 rounds in opposite order
cd ~/p100-opt; . ./g2env.sh; mkdir -p results/w17; export WAITN=900 PRE="taskset -c 0-9,11-19"; X1="${E0/LLAMA_SPLIT_EXPERTS=2/LLAMA_SPLIT_EXPERTS=1}"
one(){ local b=$1 u=$2 r=$3; case $b in up) B=base E="X=0";; new) B=f16warm E="$E0";; newx1) B=f16warm E="$X1";; esac
  ./g2srv.sh w17 $b-u$u-r$r $B "$E" "$A0 --lazy-mode off -ub $u -b $((u*2))" g2cli.py $r pp32,pp64 2>&1 | grep -vE "CPU clock|^  |Traceback"; }
L="up:512 up:2048 up:4096 new:1344 newx1:1344 newx1:2048 newx1:4096"
for r in 0 1; do for x in $L; do one ${x%:*} ${x#*:} $r; done; L=$(echo $L | tr ' ' '\n' | tac | tr '\n' ' '); done
echo "ALL DONE"
