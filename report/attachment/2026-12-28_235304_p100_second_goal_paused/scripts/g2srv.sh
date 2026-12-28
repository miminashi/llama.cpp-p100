#!/bin/bash
# usage: g2srv.sh <outdir> <tag> <build> "<env>" "<server args>" <client.py> <client args...> ; server on 4 GPUs with MTP, runs one client
O=~/p100-opt/results/$1; T=$2; B=$3; E=$4; A=$5; C=$6; shift 6; mkdir -p $O; cd ~/p100-opt
M=${MODEL:-$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}; G=${G:-0,1,2,3}; PORT=${PORT:-18080}; L=$HOME/p100-opt/$B/build/bin
maxt(){ nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1; }
for i in $(seq 200); do [ $(maxt) -le 60 ] && break; sleep 2; done; [ $(maxt) -le 60 ] || { echo "$T skipped: too hot"; exit 1; }
env $E LD_LIBRARY_PATH=$L:$HOME/nccl/lib CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G $L/llama-server -m $M -ngl 99 -fa on -np 1 --host 127.0.0.1 --port $PORT $A > $O/$T.srv 2>&1 & P=$!
nvidia-smi -i $G --query-gpu=index,temperature.gpu,power.draw,clocks.sm,utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 > $O/$T.smi & S=$!
(while sleep 2; do [ $(maxt) -ge 80 ] && { echo "$T HOT, stopped"; kill $P; break; }; done) & W=$!
trap 'kill $W $S $P 2>/dev/null; wait $P 2>/dev/null' EXIT
for i in $(seq 150); do curl -sf 127.0.0.1:$PORT/health >/dev/null && break; kill -0 $P 2>/dev/null || { echo "$T server died"; tail -12 $O/$T.srv; exit 1; }; sleep 1; done
python3 -I $C $PORT $O/$T.json "$@"; rc=$?
awk -F', ' -v t="$T" '$5>20{n++;if(!m||$4<m)m=$4} {if($2>h)h=$2; if($6>v[$1])v[$1]=$6} END{printf "%s rc='$rc' min clock %d%s maxT %d VRAM %s/%s/%s/%s\n",t,m,(m<1150?" ** THROTTLED **":""),h,v[0],v[1],v[2],v[3]}' $O/$T.smi
exit $rc
