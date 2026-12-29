#!/bin/bash
# fill.sh <outdir> <new build> <new args> "<round:part ...>" "<tg rounds>": pairs that judge.sh could not finish because a run was skipped as too hot
# same rule as judge.sh, a pair is kept only if both runs are clean, tries 4-6, longer wait for 60 C
cd ~/p100-opt; . ./g2env.sh; O=$1 N=$2 NA=$3; S0=$SECONDS
export PRE="taskset -c 0-9,11-19" WAITN=900
python3 -I thr.py results/$O/fill.thr & H=$!; trap "kill $H" EXIT
one(){ [ $1 = b ] && ./g2srv.sh $O $2 g2base "$E0" "$A0 -ub 512" g2cli.py $3 $4 || true; [ $1 = n ] && ./g2srv.sh $O $2 $N "$E0" "$A0 $NA" g2cli.py $3 $4 || true; }
for r in $5; do [ $((r%2)) = 0 ] && ORD="b n" || ORD="n b"
  for d in 0 32768 65536; do for b in $ORD; do
    [ $b = b ] && B=g2base U="-ub 512" || { B=$N; U="$NA"; }
    taskset -c 0-9,11-19 uclampset -m 1024 ./bench.sh $O $b-tg$d-r$r $B 0,1,2,3 "$E0" -sm tensor $U -p 0 -n 128 -r 3 -d $d
  done; done; done
for RP in $4; do r=${RP%%:*} P=${RP#*:}; [ $((r%2)) = 0 ] && ORD="b n" || ORD="n b"; t=${P//,/}
  for try in 4 5 6; do bad=0
    for b in $ORD; do X=$(one $b $b-r$r-$t-t$try $r $P 2>&1); echo "$(date +%T) $X"; echo "$X" | grep -qE '\*\*|HOT|died|skipped|rc=[1-9]' && bad=1; echo "$X" | grep -q 'rc=0' || bad=1; done
    [ $bad = 0 ] && { echo "OK r$r $t try $try"; echo "$r $t $try" >> results/$O/ok; break; } || echo "NOT CLEAN r$r $t try $try"
  done; done
echo "done $((SECONDS-S0)) s"
