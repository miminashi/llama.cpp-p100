#!/bin/bash
# nsrv.sh <tag> <build> <PARTS> <ROUND> [extra server args]: nsys timeline of the last MTP cycles in llama-server
cd ~/p100-opt; . ./g2env.sh; T=$1 B=$2 PARTS=$3 RND=$4; shift 4; R=results/trace; L=$PWD/$B/build/bin; PORT=18081
pgrep -x llama-server >/dev/null && { echo "a llama-server is running"; exit 1; }
M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
env $E0 $EXTRA LD_LIBRARY_PATH=$L:$HOME/nccl/lib CUDA_DEVICE_ORDER=PCI_BUS_ID nsys launch -t cuda --cuda-graph-trace=node --session-new=mtp$T $L/llama-server -m $M -ngl 99 -fa on -np 1 --host 127.0.0.1 --port $PORT $A0 -ub 512 "$@" > $R/$T.srv 2>&1 & P=$!
for i in $(seq 100); do curl -sf 127.0.0.1:$PORT/health >/dev/null && break; kill -0 $P 2>/dev/null || { tail -5 $R/$T.srv; exit 1; }; sleep 1; done
python3 -I g2cli.py $PORT $R/$T.json $RND $PARTS
nsys start --session=mtp$T -f true --stats=false -o $R/$T 2>&1 | tail -2; python3 -I g2cli.py $PORT $R/$T-2.json $RND $PARTS; nsys stop --session=mtp$T 2>&1 | tail -2
S=$(pgrep -f "llama-server .*--port $PORT" | tr "\n" " "); kill -INT $S 2>/dev/null; wait $P 2>/dev/null; nsys shutdown --session=mtp$T >/dev/null 2>&1
nsys export -t sqlite --force-overwrite true -o $R/$T.sqlite $R/$T.nsys-rep >/dev/null 2>&1; ls -la $R/$T.sqlite && python3 -I cyc2.py $R/$T.sqlite 40
