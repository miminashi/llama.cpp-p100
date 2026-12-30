#!/bin/bash
# w2.sh: 1. CPU profile of the MTP generation  2. ubatch sweep of the final build: prompt 32k/64k and tg128 at 64k, 2 rounds in opposite order
cd ~/p100-opt; . ./g2env.sh; O=w2; mkdir -p results/$O; export WAITN=900 WAITB=500 PRE="taskset -c 0-9,11-19"
echo "== profile"; which perf; cat /proc/sys/kernel/perf_event_paranoid
if which perf >/dev/null; then
  ( until curl -sf 127.0.0.1:18080/health >/dev/null; do sleep 1; done; sleep 20; perf record -F 999 -g -p $(pgrep -x llama-server) -o results/$O/perf.data -- sleep 20 > results/$O/perf.log 2>&1 ) &
fi
./g2srv.sh $O prof-g0 step10 "$E0" "$A0 -ub 1344 -b 2688" g2cli.py 1 g0; wait
echo "== ubatch sweep"
for r in 0 1; do L="512 768 1024 1344 1792"; [ $r = 1 ] && L="1792 1344 1024 768 512"
  for u in $L; do
    ./g2srv.sh $O u$u-r$r step10 "$E0" "$A0 -ub $u -b $((u*2))" g2cli.py 0 pp32,pp64
    taskset -c 0-9,11-19 uclampset -m 1024 ./bench.sh $O tg-u$u-r$r step10 0,1,2,3 "$E0" -sm tensor -ub $u -b $((u*2)) -p 0 -n 128 -r 3 -d 65536
  done; done
echo "ALL DONE"
