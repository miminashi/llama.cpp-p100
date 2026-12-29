#!/bin/bash
# w4.sh: 27B server again in short runs (prompt and generation apart), then a kernel timeline of the 35B verify step (3 tokens)
cd ~/p100-opt; . ./g2env.sh; O=w4; mkdir -p results/$O; export WAITN=900 PRE="taskset -c 0-9,11-19"
export MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf
for r in 0 1 2; do [ $((r%2)) = 0 ] && L="u n" || L="n u"
  for P in pp32 g0,g32; do for v in $L; do [ $v = u ] && B=base E="X=0" || { B=step10; E="$E0 GGML_CUDA_F16_CACHE_MB=8000"; }
    ./g2srv.sh $O 27$v-r$r-${P//,/} $B "$E" "-sm tensor -c 131072" g2cli.py ${r}q2 $P 2>&1 | grep -vE "^  |Traceback|CPU clock"; done; done; done
unset MODEL; R=results/trace; M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
for x in "ub3f:-p 96 -n 0 -b 3 -ub 3" "tgf:-p 0 -n 32"; do T=${x%%:*}
  env $E0 CUDA_DEVICE_ORDER=PCI_BUS_ID nsys profile -f true -t cuda --cuda-graph-trace=node -o $R/$T --stats=false step10/build/bin/llama-bench -m $M -ngl 99 -fa 1 -r 1 -sm tensor ${x#*:} > $R/$T.out 2>&1
  grep -E "tg|pp" $R/$T.out | tail -1; nsys export -t sqlite --force-overwrite true -o $R/$T.sqlite $R/$T.nsys-rep > /dev/null 2>&1; echo "== $T"; python3 -I kern.py $R/$T.sqlite 5 60; done
echo "ALL DONE"
