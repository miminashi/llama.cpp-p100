#!/bin/bash
cd ~/p100-opt; S=$SECONDS; bash ops14.sh; echo "ops $((SECONDS-S)) s"
E="GGML_CUDA_ALLREDUCE=flat GGML_CUDA_GRAPHS_PRE_VOLTA=1 NCCL_PROTO=Simple LLAMA_SPLIT_EXPERTS=2 LLAMA_SPLIT_ATTN_REPLICAS=1"; D="--spec-type draft-mtp --spec-draft-n-max 2"
for i in 1 2 3; do
 ./bench.sh fin baseT4-pp-$i base 0,1,2,3 "" -sm tensor -p 512 -n 0 -r 3
 ./bench.sh fin baseT2-tg-$i base 2,3 "" -sm tensor -p 0 -n 128 -r 3
 ./bench.sh fin new-$i step14 0,1,2,3 "$E" -sm tensor -p 512 -n 128 -r 3
 ./bench.sh fin baseT4-pp32k-$i base 0,1,2,3 "" -sm tensor -p 512 -n 0 -r 2 -d 32768
 ./bench.sh fin baseT2-tg32k-$i base 2,3 "" -sm tensor -p 0 -n 128 -r 2 -d 32768
 ./bench.sh fin new-32k-$i step14 0,1,2,3 "$E" -sm tensor -p 512 -n 128 -r 2 -d 32768
 ./mtp.sh mtpfin baseT2-$i base 2,3 "" -sm tensor $D
 ./mtp.sh mtpfin new-$i step14 0,1,2,3 "$E" -sm tensor $D
 echo "round $i $((SECONDS-S)) s"
done
./kld.sh fin-baseT2 base 2,3 "" -sm tensor; ./kld.sh fin-baseT4 base 0,1,2,3 "" -sm tensor
./kld.sh fin-new-ub512 step14 0,1,2,3 "$E" -sm tensor; ./kld.sh fin-new-ub3 step14 0,1,2,3 "$E" -sm tensor -b 3 -ub 3; ./kld.sh fin-new-ub1 step14 0,1,2,3 "$E" -sm tensor -b 1 -ub 1
for t in fin-baseT2 fin-baseT4 fin-new-ub512 fin-new-ub3 fin-new-ub1; do echo "$t $(grep -aE '^ *99.0% +KLD|Mean +KLD|Same top|Mean PPL\(Q\)/' results/kld/$t.log | tr -s ' ' | tr '\n' '|')"; done
echo "FINALDONE $((SECONDS-S)) s"
