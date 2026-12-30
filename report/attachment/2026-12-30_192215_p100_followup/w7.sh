#!/bin/bash
# w7.sh: --spec-draft-n-max 1 to 4 with the final build, generation at 0 and 32k, 2 rounds with other questions and opposite order
cd ~/p100-opt; . ./g2env.sh; O=w7; mkdir -p results/$O; export WAITN=900 PRE="taskset -c 0-9,11-19"
cat $HOME/models/Qwen4-35B-A3B-GGUF/*UD-Q4_K_XL*.gguf > /dev/null
for r in 0 1; do L="2 1 3 4"; [ $r = 1 ] && L="4 3 1 2"
  for n in $L; do ./g2srv.sh $O d$n-r$r step10 "$E0" "$A0 -ub 1344 -b 2688 --spec-draft-n-max $n" g2cli.py ${r}q4 g0,g32 2>&1 | grep -v "CPU clock"; done; done
echo "ALL DONE"
