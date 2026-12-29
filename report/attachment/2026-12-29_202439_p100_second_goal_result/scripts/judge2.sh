#!/bin/bash
# judge.sh <outdir> <new build> <new server args> [rounds]: alternating rounds of the baseline (g2base) and the new build
# rule for both builds: if one of the two runs of a pair is not clean (UNSTABLE, THROTTLED, CPU SLOW, HOT, failed), the pair is measured again, at most 3 tries, all tries stay on disk
cd ~/p100-opt; . ./g2env.sh; O=$1 N=$2 NA=$3 RS=${4:-0 1 2}; S0=$SECONDS; mkdir -p results/$O
export PRE="taskset -c 0-9,11-19" WAITN=900
cat ~/models/Qwen4-35B-A3B-GGUF/*.gguf ~/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf > /dev/null # the embedding table is read from the page cache, not from the disk
python3 -I thr.py results/$O/all.thr & H=$!; trap "kill $H" EXIT
one(){ [ $1 = b ] && ./g2srv.sh $O $2 g2base "$E0" "$A0 -ub 512" g2cli.py $3 $4 || true; [ $1 = n ] && ./g2srv.sh $O $2 $N "$E0" "$A0 $NA" g2cli.py $3 $4 || true; }
for r in $RS; do
  [ $((r%2)) = 0 ] && ORD="b n" || ORD="n b"
  for P in pp32,g0,g32 pp64,g64; do for try in 1 2 3; do
    t=${P//,/}; bad=0
    for b in $ORD; do X=$(one $b $b-r$r-$t-t$try $r $P 2>&1); echo "$X"; echo "$X" | grep -qE '\*\*|HOT|died|skipped|rc=[1-9]' && bad=1; echo "$X" | grep -q 'rc=0' || bad=1; done
    [ $bad = 0 ] && { echo "OK r$r $t try $try"; echo "$r $t $try" >> results/$O/ok; break; } || echo "NOT CLEAN r$r $t try $try"
  done; done
  for d in 0 32768 65536; do for b in $ORD; do
    [ $b = b ] && B=g2base U="-ub 512" || { B=$N; U="$NA"; }
    taskset -c 0-9,11-19 uclampset -m 1024 ./bench.sh $O $b-tg$d-r$r $B 0,1,2,3 "$E0" -sm tensor $U -p 0 -n 128 -r 3 -d $d
  done; done
  echo "round $r done $((SECONDS-S0)) s"
done
