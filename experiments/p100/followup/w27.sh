#!/bin/bash
# w27.sh: after w25: builds the parallel state read (ckget) and a debug build that compares it with the serial read byte by byte (ckgetdbg), runs both, then starts w26
cd ~/p100-opt; . ./g2env.sh; while pgrep -xf "/bin/bash ./w25.sh" >/dev/null; do sleep 3; done
[ -e ckget ] || { cp -a cktail ckget && sed -i "s#p100-opt/cktail#p100-opt/ckget#g" ckget/build/CMakeCache.txt && (cd ckget && patch -p1 < ../ckget.patch) && ./build.sh ckget || exit 1; }
[ -e ckgetdbg ] || { cp -a ckget ckgetdbg && sed -i "s#p100-opt/ckget#p100-opt/ckgetdbg#g" ckgetdbg/build/CMakeCache.txt && cp meta_dbg.cpp ckgetdbg/ggml/src/ggml-backend-meta.cpp && ./build.sh ckgetdbg || exit 1; }
export WAITN=900 PRE="taskset -c 0-9,11-19"
for b in ckgetdbg ckget; do ./g2srv.sh w27 $b $b "$E0" "$A0 --lazy-mode off -ub 1344 -b 2688 -lv 5" ck1.py 2>&1; grep -a CKGET results/w27/$b.srv | tail -12; done
echo "ALL DONE"; exec ./w26.sh > logs/w26.log 2>&1
