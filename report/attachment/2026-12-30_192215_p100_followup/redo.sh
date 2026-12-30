#!/bin/bash
# redo.sh: after w1.sh, measure again the runs that overlapped: n512 at 64k and the first flat round
cd ~/p100-opt; . ./g2env.sh; export WAITB=500
while pgrep -xf "/bin/bash ./w1.sh" >/dev/null; do sleep 3; done
for f in w1/n512-r0 flat/flat-tg-r0 flat/flat-ub3-r0; do for e in json smi err; do mv results/$f.$e results/$f.$e.overlap; done; done
P="taskset -c 0-9,11-19 uclampset -m 1024"
$P ./bench.sh flat flat-tg-r0 step10 0,1,2,3 "$E0" -sm tensor -p 0 -n 128 -r 3
$P ./bench.sh flat flat-ub3-r0 step10 0,1,2,3 "$E0" -sm tensor -p 384 -n 0 -b 3 -ub 3 -r 3
for v in b512:g2base n512:step10; do $P ./bench.sh w1 ${v%%:*}-r3 ${v#*:} 0,1,2,3 "$E0" -sm tensor -ub 512 -b 1024 -p 0 -n 128 -r 3 -d 65536; done
echo "ALL DONE"
