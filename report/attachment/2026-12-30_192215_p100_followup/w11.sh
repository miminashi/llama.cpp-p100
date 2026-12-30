#!/bin/bash
# w11.sh: main thread profile of the generation with a changing batch length (--spec-draft-p-min 0.7) against the constant one
cd ~/p100-opt; t(){ nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for x in 0.7 0; do for i in $(seq 300); do [ $(t) -le 65 ] && break; sleep 2; done
 echo "== p-min $x"; ./psrv.sh pmin$x f16warm g0 1q4 -ub 1344 -b 2688 --lazy-mode off --spec-draft-p-min $x 2>&1 | head -90; done
echo "ALL DONE"
