#!/bin/bash
# w6.sh: after w5b, build the switchable Q8_0 kernel and compare the modes with batches of 3 tokens (2 rounds, order reversed)
cd ~/p100-opt; while pgrep -f "^/bin/bash ./w5b.sh" > /dev/null; do sleep 3; done; pgrep -x "llama-server|llama-bench" && exit 1
[ -d q8nc ] || { mkdir q8nc && tar -C step10 --exclude=./build -cf - . | tar -C q8nc -xf - && patch -d q8nc -p1 < q8nc.patch || exit 1; }
./build.sh q8nc || exit 1
. ./g2env.sh; R=results/q8nc; mkdir -p $R; M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
maxt(){ nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
A="0 14 12 11 24 22 21 42 44"; for r in 0 1; do for m in $A; do for i in $(seq 300); do [ $(maxt) -le 65 ] && break; sleep 2; done
  env $E0 GGML_CUDA_Q8NC=$m CUDA_DEVICE_ORDER=PCI_BUS_ID q8nc/build/bin/llama-bench -m $M -ngl 99 -fa 1 -sm tensor -p 384 -n 0 -b 3 -ub 3 -r 6 -o jsonl > $R/$m-$r.json 2> $R/$m-$r.err
  python3 -I -c "import json,sys;d=json.loads(open('$R/$m-$r.json').readline());print('mode $m r$r',round(d['avg_ts'],2),'+-',round(d['stddev_ts'],2),'ms/batch',round(3000/d['avg_ts'],3))" || tail -2 $R/$m-$r.err; done; A=$(echo $A | tr ' ' '\n' | tac | tr '\n' ' '); done; echo "ALL DONE"
