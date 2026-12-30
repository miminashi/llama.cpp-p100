#!/bin/bash
# w10.sh: --spec-draft-p-min with 2 to 4 draft tokens, generation at 0 and 32k, 2 rounds with other questions and opposite order
cd ~/p100-opt; . ./g2env.sh; O=w10; mkdir -p results/$O; export WAITN=900 PRE="taskset -c 0-9,11-19"
for r in 0 1; do L="2:0 2:0.4 2:0.7 3:0.4 3:0.7 4:0.7"; [ $r = 1 ] && L="4:0.7 3:0.7 3:0.4 2:0.7 2:0.4 2:0"
  for x in $L; do n=${x%:*} p=${x#*:}; ./g2srv.sh $O k$n-p$p-r$r f16warm "$E0" "$A0 -ub 1344 -b 2688 --lazy-mode off --spec-draft-n-max $n --spec-draft-p-min $p" g2cli.py ${r}q4 g0,g32 2>&1 | grep -v "CPU clock"; done; done
echo "ALL DONE"
