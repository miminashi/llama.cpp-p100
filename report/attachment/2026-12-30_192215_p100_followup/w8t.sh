#!/bin/bash
# w8t.sh: does -np 4 with MTP start and answer on both builds
cd ~/p100-opt; . ./g2env.sh; O=w8t; mkdir -p results/$O; export WAITN=900 PRE="taskset -c 0-9,11-19"
./g2srv.sh $O new step10 "$E0" "$A0 -ub 1344 -b 2688 -np 4" npcli.py 1,4
./g2srv.sh $O up base "X=0" "$A0 -np 4" npcli.py 1,4
for t in new up; do echo "== $t"; grep -iE "error|out of memory|abort|n_seq_max|n_ctx_seq|slots|unified" results/$O/$t.srv | cut -c1-160 | head -12; done
echo "ALL DONE"
