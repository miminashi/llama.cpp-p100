#!/bin/bash
# w21.sh: op tests that w18.sh missed: names that the tests build at run time, and MUL_MAT cases of other test classes
cd ~/p100-opt; ulimit -c 0; O=results/ops/w21; mkdir -p $O; rm -f $O/*
while pgrep -xf "/bin/bash ./w20.sh" >/dev/null; do sleep 3; done; S=$SECONDS
for x in new:f16warm base:base; do b=${x%:*} d=${x#*:}
  while read -r n; do echo "$d|$b-$n|$n|"; done < names2.txt
  i=0; while read -r v; do i=$((i+1)); p=$(printf '%s' "$v" | sed 's/[][]/\\&/g'); echo "$d|$b-TWO-$i|MUL_MAT|^$p\$"; done < mm_missing2.txt; done > $O/queue
one(){ IFS='|' read -r d n op p <<< "$2"; CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$((SLOT%4)) timeout 900 $d/build/bin/test-backend-ops test -b CUDA0 -o $op ${p:+-p "$p"} > $1/$n.log 2>&1 < /dev/null; echo $? > $1/$n.rc; }; export -f one
tr '\n' '\0' < $O/queue | xargs -0 -P 8 --process-slot-var=SLOT -I{} bash -c 'one "$0" "$1"' $O {} 2>/dev/null
echo "$(wc -l < $O/queue) runs, $((SECONDS-S)) s"; python3 -I opsum.py $O; tar czf results/ops/w21.tar.gz -C results/ops w21; echo "ALL DONE"
