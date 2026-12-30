#!/bin/bash
# w20.sh: three checks in alternating rounds. A pair with a throttled, hot or failed run is measured again, at most 3 tries, all tries stay in the log
# 1. 27B generation at -ub 4096, upstream and current  2. 35B prompts at -ub 512, first goal build and current  3. 35B MTP with 2 and 3 draft tokens, 48 questions per context
cd ~/p100-opt; . ./g2env.sh; while pgrep -xf "/bin/bash ./w19.sh" >/dev/null; do sleep 3; done
O=w20; mkdir -p results/$O; export WAITN=900 PRE="taskset -c 0-9,11-19"; Q27=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf
cat $HOME/models/Qwen4-35B-A3B-GGUF/*UD-Q4_K_XL*.gguf $Q27 > /dev/null
one(){ local v=$1 r=$2 t=$3; case $v in
  27u) STARTT=55 MODEL=$Q27 ./g2srv.sh $O $v-r$r-t$t base "X=0" "-sm tensor -c 131072 -ub 4096 -b 8192" g2cli.py ${r}q2 g0,g32;;
  27n) STARTT=55 MODEL=$Q27 ./g2srv.sh $O $v-r$r-t$t f16warm "$E0" "-sm tensor -c 131072 -ub 4096 -b 8192" g2cli.py ${r}q2 g0,g32;;
  512b) ./g2srv.sh $O $v-r$r-t$t g2base "$E0" "$A0 -ub 512" g2cli.py $r pp32,pp64;;
  512n) ./g2srv.sh $O $v-r$r-t$t f16warm "$E0" "$A0 -ub 512" g2cli.py $r pp32,pp64;;
  k2) ./g2srv.sh $O $v-r$r-t$t f16warm "$E0" "$A0 -ub 1344 -b 2688" g2cli.py $r g0,g32;;
  k3) ./g2srv.sh $O $v-r$r-t$t f16warm "$E0" "$A0 -ub 1344 -b 2688 --spec-draft-n-max 3" g2cli.py $r g0,g32;; esac 2>&1; }
for P in "27u 27n" "512b 512n" "k2 k3"; do set -- $P; for r in 0 1 2; do [ $((r%2)) = 0 ] && L="$1 $2" || L="$2 $1"
  for t in 1 2 3; do bad=0; for v in $L; do X=$(one $v $r $t); echo "$X" | grep -vE "^  |Traceback"; echo "$X" | grep -qE '\*\*|HOT|died|skipped|rc=[1-9]' && bad=1; echo "$X" | grep -q 'rc=0' || bad=1; done
    [ $bad = 0 ] && { echo "OK $1/$2 r$r try $t"; break; } || echo "NOT CLEAN $1/$2 r$r try $t"; done; done; done
echo "ALL DONE"
