#!/bin/bash
# w18.sh: every op test of upstream (base) and the current build (f16warm) in the same session, each op, type and unreached MUL_MAT case in its own process
cd ~/p100-opt; ulimit -c 0; O=results/ops/w18; mkdir -p $O; rm -f $O/*; S=$SECONDS
while pgrep -xf "/bin/bash ./w17.sh" >/dev/null; do sleep 3; done
f16warm/build/bin/test-backend-ops --list-ops 2>/dev/null | grep -oE '^ *[A-Z][A-Z0-9_]+$' | tr -d ' ' | sort -u > list18
T=$(sed -E 's/^.*GGML_TYPE_//' types18)
{ for x in new:f16warm base:base; do b=${x%:*} d=${x#*:}
  for o in MUL_MAT_FUSION MUL_MAT_ID CPY FLASH_ATTN_EXT; do echo "$d|$b-$o|$o|"; done
  for o in $(grep -vxE 'MUL_MAT_FUSION|MUL_MAT_ID|CPY|FLASH_ATTN_EXT' list18) $(cat descs | grep -vxFf list18); do echo "$d|$b-$o|$o|"; done
  for t in $T; do echo "$d|$b-MM-$t|MUL_MAT|type_a=$t,.*k_v=0,"; done
  i=0; while read -r v; do i=$((i+1)); p=$(printf '%s' "$v" | sed 's/[][]/\\&/g'); echo "$d|$b-ONE-$i|MUL_MAT|^$p\$"; done < mm_missing.txt; done; } > $O/queue
one(){ IFS='|' read -r d n op p <<< "$2"; CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$((SLOT%4)) timeout 900 $d/build/bin/test-backend-ops test -b CUDA0 -o $op ${p:+-p "$p"} > $1/$n.log 2>&1 < /dev/null; echo $? > $1/$n.rc; }; export -f one
tr '\n' '\0' < $O/queue | xargs -0 -P 8 --process-slot-var=SLOT -I{} bash -c 'one "$0" "$1"' $O {} 2>/dev/null
echo "$(wc -l < $O/queue) runs, $((SECONDS-S)) s"; python3 -I opsum.py $O
tar czf results/ops/w18.tar.gz -C results/ops w18; echo "ALL DONE"
