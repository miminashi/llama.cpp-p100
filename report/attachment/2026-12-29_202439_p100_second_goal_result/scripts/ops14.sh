#!/bin/bash
# every op of step14 in its own process, 2 per GPU from one queue, compared with the base results of 12:20
cd ~/p100-opt; O=results/ops/per14; mkdir -p $O; rm -f $O/*
step14/build/bin/test-backend-ops --list-ops 2>/dev/null | grep -oE '^ *[A-Z][A-Z0-9_]+$' | tr -d ' ' | sort -u > $O/list
( printf '%s\n' MUL_MAT MUL_MAT_FUSION MUL_MAT_ID CPY RMS_NORM_MUL_ROPE IM2COL FLASH_ATTN_EXT; grep -vxE 'MUL_MAT|MUL_MAT_FUSION|MUL_MAT_ID|CPY|RMS_NORM_MUL_ROPE|IM2COL|FLASH_ATTN_EXT' $O/list ) | grep -xFf $O/list > $O/queue
one(){ O=$1 g=$(( ($3-1) % 4 )) op=$2; CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g timeout 900 step14/build/bin/test-backend-ops test -b CUDA0 -o $op > $O/$op.log 2>&1 < /dev/null; echo $? > $O/$op.rc; }; export -f one
xargs -a $O/queue -P 8 --process-slot-var=SLOT -I{} bash -c 'one '$O' {} $((SLOT+1))'
while read o; do n=$(grep -aoE "[0-9]+/[0-9]+ tests passed" $O/$o.log)/$(cat $O/$o.rc); b=$(grep -aoE "[0-9]+/[0-9]+ tests passed" results/ops/per/base-$o.log 2>/dev/null)/$(cat results/ops/per/base-$o.rc 2>/dev/null); [ "$n" = "$b" ] || echo "DIFF $o base=$b step14=$n"; done < $O/list
echo "ops $(wc -l < $O/list) nonzero: $(for r in $(grep -Lx 0 $O/*.rc); do echo -n "$(basename $r .rc)=$(cat $r) "; done) FAIL lines $(cat $O/*.log | grep -ac FAIL)"
