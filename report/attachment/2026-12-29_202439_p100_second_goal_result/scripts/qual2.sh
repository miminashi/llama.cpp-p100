#!/bin/bash
# qual2.sh <tag>: checks of the final build: MUL_MAT with the fp16 cache, all op tests, KLD of 35B and 27B
cd ~/p100-opt; . ./g2env.sh; T=$1; S=$SECONDS; O=results/ops/f16; mkdir -p $O; rm -f $O/*
one(){ g=$(( SLOT % 4 )); IFS='|' read c t <<< "$2"; CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g GGML_CUDA_F16_CACHE_MB=$c GGML_CUDA_F16_CACHE_ANY=1 timeout 900 step10/build/bin/test-backend-ops test -b CUDA0 -o MUL_MAT -p "type_a=$t,.*k_v=0" > $1/$c-$t.log 2>&1 < /dev/null; echo $? > $1/$c-$t.rc; }; export -f one
TY="q4_0 q4_1 q5_0 q5_1 q8_0 q4_K q3_K q5_K q6_K q2_K iq4_nl iq4_xs iq3_s iq2_xxs"
for t in $TY; do for c in 0 4000; do echo "$c|$t"; done; done | xargs -d '\n' -P 8 --process-slot-var=SLOT -I{} bash -c "one $O \"{}\""
for t in $TY; do echo -n "$t: "; for c in 0 4000; do echo -n "$(grep -aoE '[0-9]+/[0-9]+ tests passed' $O/$c-$t.log | head -1) rc$(cat $O/$c-$t.rc) | "; done; echo; done; echo "f16 $((SECONDS-S)) s"
bash ops14.sh; bash ops14b.sh; echo "ops $((SECONDS-S)) s"
cool(){ for i in $(seq 300); do [ $(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1) -le 62 ] && break; sleep 2; done; }
K=results/kld/base-layer.kld
cool; ./kldx.sh $T-new step10 0,1,2,3 $K "$E0" -ngl 99 -sm tensor -ub 512
cool; ./kldx.sh $T-base base 0,1,2,3 $K "" -ngl 99 -sm tensor -ub 512
cool; ./kldx.sh $T-new8k step10 0,1,2,3 results/kldx/ref8k.kld "$E0" -ngl 99 -sm tensor -ub 1344 -c 8192 -b 8192 --chunks 2
cool; ./kldx.sh $T-newub3 step10 0,1,2,3 $K "$E0" -ngl 99 -sm tensor -b 3 -ub 3
export MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf
cool; ./kldx.sh $T-27new step10 0,1,2,3 results/kldx/ref27.kld "$E0 GGML_CUDA_F16_CACHE_MB=10000" -ngl 99 -sm tensor -ub 512
cool; ./kldx.sh $T-27ub1 step10 0,1,2,3 results/kldx/ref27.kld "$E0 GGML_CUDA_F16_CACHE_MB=10000" -ngl 99 -sm tensor -b 1 -ub 1 --chunks 10
echo "total $((SECONDS-S)) s"
