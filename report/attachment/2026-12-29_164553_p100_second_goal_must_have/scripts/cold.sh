#!/bin/bash
# cold.sh: one new build run on 64k questions with the embedding table out of the page cache, then in it
cd ~/p100-opt; . ./g2env.sh; export PRE="taskset -c 0-9,11-19" WAITN=900
F=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
c(){ echo "$1 cached $(fincore -bno RES $F) of $(stat -c %s $F), $(grep pgmajfault /proc/vmstat), $(grep pgpgin /proc/vmstat)"; }
run(){ c "$1 before"; ./g2srv.sh cold $1 step10 "$E0" "$A0 -ub 1344 -b 2688" g2cli.py 0 g0 2>&1; c "$1 after"; }
python3 -I -c "
import os,sys
f=os.open(sys.argv[1],os.O_RDONLY); os.posix_fadvise(f,0,0,os.POSIX_FADV_DONTNEED)" $F
run cold
cat $F > /dev/null
run warm
