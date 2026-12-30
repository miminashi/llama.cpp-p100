#!/bin/bash
# the CPU clock request of the server is at the maximum, schedutil drops the main thread to 1.1-2.0 GHz at times
# usage: g2srv.sh <outdir> <tag> <build> "<env>" "<server args>" <client.py> <client args...> ; server on 4 GPUs with MTP, runs one client
O=~/p100-opt/results/$1; T=$2; B=$3; E=$4; A=$5; C=$6; shift 6; mkdir -p $O; cd ~/p100-opt
M=${MODEL:-$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}; G=${G:-0,1,2,3}; PORT=${PORT:-18080}; L=$HOME/p100-opt/$B/build/bin
maxt(){ nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for i in $(seq ${WAITN:-400}); do t0=$(maxt); [ $t0 -le ${STARTT:-65} ] && break; sleep 2; done; [ $t0 -le ${STARTT:-65} ] || { echo "$T skipped: too hot"; exit 1; }
${PRE:-} uclampset -m 1024 env $E LD_LIBRARY_PATH=$L:$HOME/nccl/lib CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G $L/llama-server -m $M -ngl 99 -fa on -np 1 --host 127.0.0.1 --port $PORT $A > $O/$T.srv 2>&1 & P=$!
nvidia-smi -i $G --query-gpu=index,temperature.gpu,power.draw,clocks.sm,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 > $O/$T.smi & S=$!
(while sleep 1; do [ $(maxt) -ge ${HOTT:-84} ] && { echo "$T HOT, stopped"; kill $P; break; }; done) & W=$!
# one busy core per socket keeps the package clocks up, the CPU clock of the main thread goes to the .cpu file
taskset -c 10 sh -c 'while :; do :; done' & Y1=$!; taskset -c 30 sh -c 'while :; do :; done' & Y2=$!
(while sleep 1; do c=$(awk '{print $39}' /proc/$P/stat 2>/dev/null) || continue; echo "$(date +%T) $c $(($(cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq)/1000)) $(cut -d' ' -f1 /proc/loadavg)"; done > $O/$T.cpu) & Y=$!
trap 'kill $Y $Y1 $Y2 $W $S $P 2>/dev/null; wait $P 2>/dev/null' EXIT
for i in $(seq 400); do curl -sf 127.0.0.1:$PORT/health >/dev/null && break; kill -0 $P 2>/dev/null || { echo "$T server died"; tail -12 $O/$T.srv; exit 1; }; sleep 1; done
python3 -I $C $PORT $O/$T.json "$@"; rc=$?
awk -F', ' -v t="$T" '$5>20{n++;if(!m||$4<m)m=$4} {if($2>h)h=$2; if($6>v[$1])v[$1]=$6} END{printf "%s rc='$rc' min clock %d%s maxT %d VRAM %s/%s/%s/%s\n",t,m,(m<1150?" ** THROTTLED **":""),h,v[0],v[1],v[2],v[3]}' $O/$T.smi
awk -v t="$T" '{n++; if($3<3000)l++} END{printf "%s CPU clock below 3 GHz: %d of %d s%s\n",t,l,n,(l>0.1*n?" ** CPU SLOW **":"")}' $O/$T.cpu
exit $rc
