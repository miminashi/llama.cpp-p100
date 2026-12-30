#!/bin/bash
# psrv.sh <tag> <build> <PARTS> <ROUND> [server args]: main thread profile of llama-server without nsys
cd ~/p100-opt; . ./g2env.sh; T=$1 B=$2 PARTS=$3 RND=$4; shift 4; R=results/trace; L=$PWD/$B/build/bin; PORT=18081
[ prof.so -nt prof.c ] || gcc -shared -fPIC -O2 -o prof.so prof.c -ldl -lrt || exit 1
pgrep -x llama-server >/dev/null && { echo "a llama-server is running"; exit 1; }
M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
uclampset -m 1024 env $E0 $EXTRA PROF_OUT=$R/$T.prof LD_PRELOAD=$PWD/prof.so LD_LIBRARY_PATH=$L:$HOME/nccl/lib CUDA_DEVICE_ORDER=PCI_BUS_ID $L/llama-server -m $M -ngl 99 -fa on -np 1 --host 127.0.0.1 --port $PORT $A0 -ub 512 "$@" > $R/$T.srv 2>&1 & P=$!
trap 'kill $P 2>/dev/null' EXIT
for i in $(seq 100); do curl -sf 127.0.0.1:$PORT/health >/dev/null && break; kill -0 $P 2>/dev/null || { tail -5 $R/$T.srv; exit 1; }; sleep 1; done
python3 -I g2cli.py $PORT $R/$T.json $RND $PARTS; kill -USR2 $P
O=$(python3 -I g2cli.py $PORT $R/$T-2.json $RND $PARTS); echo "$O"; kill -INT $P; wait $P
python3 -I profan.py $R/$T.prof $(echo "$O" | grep -oE 'cycle [0-9.]+' | cut -d' ' -f2)
