#!/bin/bash
# w8.sh: 1, 2 and 4 clients at the same time (-np 4), with and without MTP, final build and upstream, 2 rounds in opposite order
cd ~/p100-opt; . ./g2env.sh; O=w8; mkdir -p results/$O; export WAITN=900 PRE="taskset -c 0-9,11-19"; P="-sm tensor -c 131072 -np 4"
one(){ case $1 in
  new-d2) ./g2srv.sh $O $1-r$2 step10 "$E0" "$A0 -ub 1344 -b 2688 -np 4" npcli.py 1,2,4;;
  new-d1) ./g2srv.sh $O $1-r$2 step10 "$E0" "$A0 -ub 1344 -b 2688 -np 4 --spec-draft-n-max 1" npcli.py 1,2,4;;
  new-d0) ./g2srv.sh $O $1-r$2 step10 "$E0" "$P -ub 1344 -b 2688" npcli.py 1,2,4;;
  up-d2)  ./g2srv.sh $O $1-r$2 base "X=0" "$A0 -np 4" npcli.py 1,2,4;;
  up-d0)  ./g2srv.sh $O $1-r$2 base "X=0" "$P" npcli.py 1,2,4;; esac 2>&1 | grep -v "CPU clock"; }
for c in new-d2 new-d0 up-d0 new-d1 up-d2; do one $c 0; done; for c in up-d2 new-d1 up-d0 new-d0 new-d2; do one $c 1; done
echo "ALL DONE"
