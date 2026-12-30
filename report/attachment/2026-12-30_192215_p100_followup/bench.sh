#!/bin/bash
# usage: bench.sh <outdir> <tag> <build> <gpus> "<env>" <llama-bench args...>
# One llama-bench run. Waits for <= 65 C first, aborts at 84 C (slowdown 82, shutdown 85).
O=~/p100-opt/results/$1; T=$2; B=$3; G=$4; E=$5; shift 5; mkdir -p $O
M=${MODEL:-$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}
maxt(){ nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for i in $(seq ${WAITB:-200}); do t0=$(maxt); [ $t0 -le ${STARTT:-65} ] && break; sleep 3; done; [ $t0 -le ${STARTT:-65} ] || { echo "$T skipped: too hot"; exit 1; }
nvidia-smi -i $G --query-gpu=index,temperature.gpu,power.draw,clocks.sm,utilization.gpu,memory.used --format=csv,noheader -l 1 > $O/$T.smi & S=$!
env $E CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G timeout 900 ~/p100-opt/$B/build/bin/llama-bench -m $M -ngl 99 -fa 1 "$@" -o json > $O/$T.json 2> $O/$T.err & P=$!
while kill -0 $P 2>/dev/null; do [ $(maxt) -ge ${HOTT:-84} ] && { echo HOT >> $O/$T.err; pkill -P $P; }; sleep 1; done
wait $P; rc=$?; kill $S
python3 -I - $O $T $rc <<'P'
import json,sys
o,t,rc=sys.argv[1:]
rows=[l.split(', ') for l in open(f'{o}/{t}.smi') if l.count(',')==5]
mx=lambda i:max(int(r[i].split()[0].split('.')[0]) for r in rows)
try:
    for x in json.load(open(f'{o}/{t}.json')):
        k=(f"pp{x['n_prompt']}" if x['n_prompt'] else f"tg{x['n_gen']}")+f"@{x['n_depth']}"
        print(f"{t:26} {k:14} ub{x['n_ubatch']:<5} {x['avg_ts']:8.2f} +- {x['stddev_ts']:.2f}")
except Exception as e: print(t,'FAILED',rc,e); print(open(f'{o}/{t}.err').read()[-1500:])
ck=[int(r[3].split()[0]) for r in rows if int(r[4].split()[0])>20]
if ck: print(f"   clock avg {sum(ck)/len(ck):.0f} min {min(ck)}"+("  ** THROTTLED, INVALID **" if min(ck)<1150 else ""))
print(f"   maxT {mx(1)}C mem {mx(5)}MiB")
P
