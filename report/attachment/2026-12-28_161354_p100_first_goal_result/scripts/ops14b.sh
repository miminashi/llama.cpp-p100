#!/bin/bash
cd ~/p100-opt; O=results/ops/per14b; mkdir -p $O; rm -f $O/*
T="f32 f16 bf16 q8_0 q1_0 q4_0 q4_1 q5_0 q5_1 q4_K q3_K q5_K q6_K q2_K iq2_xs iq2_s iq2_xxs iq1_s iq1_m iq4_nl iq3_s iq3_xxs iq4_xs iq3_m tq1_0 tq2_0 mxfp4 f8_e4m3 q8_K"
one(){ g=$(( SLOT % 4 )); IFS='|' read b n op p <<< "$2"; f=$1/$b-$n; CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g timeout 900 $b/build/bin/test-backend-ops test -b CUDA0 -o $op ${p:+-p "$p"} > $f.log 2>&1 < /dev/null; echo $? > $f.rc; }; export -f one
( for t in $T; do for b in step14 base; do echo "$b|MM-$t|MUL_MAT|type_a=$t,.*k_v=0"; done; done; while read d; do echo "step14|$d|$d|"; done < descs ) | xargs -d '\n' -P 8 --process-slot-var=SLOT -I{} bash -c 'one '$O' "{}"'
r(){ echo "$(grep -aoE '[0-9]+/[0-9]+ tests passed|no test case' $1.log | head -1 | sed 's/ tests passed//')/rc$(cat $1.rc)"; }
for t in $T; do echo -n "$t base=$(r $O/base-MM-$t) new=$(r $O/step14-MM-$t) | "; done; echo
while read d; do echo -n "$d $(r $O/step14-$d) | "; done < descs; echo; grep -al "FAIL" $O/*.log
