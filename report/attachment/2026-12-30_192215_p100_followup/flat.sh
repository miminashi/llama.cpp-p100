#!/bin/bash
# flat.sh: final build with the flat allreduce and with NCCL for all sizes (both protocols), tg128 and the 3 column path in 3 rotated rounds, then MTP generation once
cd ~/p100-opt; . ./g2env.sh; O=flat; mkdir -p results/$O; export WAITN=900 WAITB=500 PRE="taskset -c 0-9,11-19"
W=$(pgrep -xf "/bin/bash ./w1.sh" | head -1); [ -n "$W" ] || { echo "w1 not found"; exit 1; }
kill -STOP $W; trap "kill -CONT $W; echo 'w1 goes on'" EXIT
while pgrep -x llama-server >/dev/null || pgrep -x llama-bench >/dev/null; do sleep 2; done; sleep 3
R="${E0#* }" # without GGML_CUDA_ALLREDUCE=flat
env_of(){ case $1 in flat) echo "$E0";; ll) echo "${R/NCCL_PROTO=Simple/NCCL_PROTO=LL}";; simple) echo "$R";; esac; }
for v in flat ll simple; do echo "$v: $(env_of $v)"; done
for r in 0 1 2; do case $r in 0) L="flat ll simple";; 1) L="simple flat ll";; 2) L="ll simple flat";; esac
  for v in $L; do
    taskset -c 0-9,11-19 uclampset -m 1024 ./bench.sh $O $v-tg-r$r step10 0,1,2,3 "$(env_of $v)" -sm tensor -p 0 -n 128 -r 3
    taskset -c 0-9,11-19 uclampset -m 1024 ./bench.sh $O $v-ub3-r$r step10 0,1,2,3 "$(env_of $v)" -sm tensor -p 384 -n 0 -b 3 -ub 3 -r 3; done; done
for v in flat ll simple; do ./g2srv.sh $O $v-g0 step10 "$(env_of $v)" "$A0 -ub 1344 -b 2688" g2cli.py 0 g0; done
