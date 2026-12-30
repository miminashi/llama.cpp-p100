#!/bin/bash
# w9.sh: 1. first request of the 27B with and without the longer warmup  2. 35B: file in the page cache against --lazy-mode off, 3 rounds
cd ~/p100-opt; while pgrep -f "^/bin/bash ./w8.sh" > /dev/null; do sleep 3; done; . ./g2env.sh; O=w9; mkdir -p results/$O; export WAITN=900 PRE="taskset -c 0-9,11-19"
[ -d f16warm ] || { mkdir f16warm && tar -C step10 --exclude=./build -cf - . | tar -C f16warm -xf - && patch -d f16warm -p1 < f16warm.patch || exit 1; }
./build.sh f16warm || exit 1
for r in 0 1 2; do L="step10 f16warm"; [ $r = 1 ] && L="f16warm step10"; for b in $L; do
  MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf ./g2srv.sh $O 27-$b-r$r $b "$E0 GGML_CUDA_F16_CACHE_MB=8000" "-sm tensor -c 131072" first.py x 2>&1; grep -E "model loaded" results/$O/27-$b-r$r.srv | cut -c1-80; done; done
cat $HOME/models/Qwen4-35B-A3B-GGUF/*UD-Q4_K_XL*.gguf > /dev/null
for r in 0 1 2; do L="auto off"; [ $r = 1 ] && L="off auto"; for m in $L; do
  ./g2srv.sh $O lazy-$m-r$r step10 "$E0" "$A0 -ub 1344 -b 2688 --lazy-mode $m" g2cli.py ${r}q4 g0,g32 2>&1; grep -E "model loaded" results/$O/lazy-$m-r$r.srv | cut -c1-80; done; done
echo "ALL DONE"
