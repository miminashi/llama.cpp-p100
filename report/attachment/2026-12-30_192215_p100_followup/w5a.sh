#!/bin/bash
# w5a.sh: kernel timeline of the 35B verify step (3 tokens) and of plain generation, final build
cd ~/p100-opt; . ./g2env.sh; R=results/trace; D=$HOME/models/Qwen4-35B-A3B-GGUF; M=$D/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
cat $D/*UD-Q4_K_XL*.gguf > /dev/null
for x in "ub3f:-p 96 -n 0 -b 3 -ub 3" "tgf:-p 0 -n 32"; do T=${x%%:*}
  env $E0 CUDA_DEVICE_ORDER=PCI_BUS_ID nsys profile -f true -t cuda --cuda-graph-trace=node -o $R/$T --stats=false step10/build/bin/llama-bench -m $M -ngl 99 -fa 1 -r 1 -sm tensor ${x#*:} > $R/$T.out 2>&1
  grep -E "tg|pp" $R/$T.out | tail -1; nsys export -t sqlite --force-overwrite true -o $R/$T.sqlite $R/$T.nsys-rep > /dev/null 2>&1; echo "== $T"; python3 -I kern.py $R/$T.sqlite 5 60; done
echo "ALL DONE"
