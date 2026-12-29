#!/bin/bash
# w1.sh: follow-up checks after the second goal: lazy mode off, tg128 at 64k by build and ubatch, 27B server with the fp16 cache
cd ~/p100-opt; . ./g2env.sh; O=w1; mkdir -p results/$O; export WAITN=900 WAITB=500 PRE="taskset -c 0-9,11-19"
F=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
ev(){ python3 -I -c "
import os,sys
f=os.open(sys.argv[1],os.O_RDONLY); os.posix_fadvise(f,0,0,os.POSIX_FADV_DONTNEED)" $F; echo "cached $(fincore -bno RES $F)"; }
echo "== lazy mode off, cold cache"; ev; S=$SECONDS
./g2srv.sh $O lazyoff step10 "$E0" "$A0 -ub 1344 -b 2688 --lazy-mode off" g2cli.py 0 g0; echo "total $((SECONDS-S)) s"; grep -E "model loaded|listening" results/$O/lazyoff.srv | cut -c1-120
cat ~/models/Qwen4-35B-A3B-GGUF/*.gguf ~/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf > /dev/null
echo "== 27B server"
for c in 40960 131072; do for m in 0 4000 8000 10000; do
  MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf ./g2srv.sh $O 27-c$c-m$m step10 "$E0 GGML_CUDA_F16_CACHE_MB=$m" "-sm tensor -c $c" g2cli.py 0q1 pp32,g32 2>&1 | grep -vE "^ |Traceback"; done; done
echo "== tg128 at 64k"
for r in 0 1 2; do L="b512 n512 b1344 n1344"; [ $((r%2)) = 1 ] && L="n1344 b1344 n512 b512"
  for v in $L; do [ ${v:0:1} = b ] && B=g2base || B=step10; u=${v:1}
    taskset -c 0-9,11-19 uclampset -m 1024 ./bench.sh $O $v-r$r $B 0,1,2,3 "$E0" -sm tensor -ub $u -b $((u*2)) -p 0 -n 128 -r 3 -d 65536; done; done
echo "ALL DONE"
