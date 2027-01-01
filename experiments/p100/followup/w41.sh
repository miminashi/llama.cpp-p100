#!/bin/bash
# w41.sh: (1) the 7 different wrong answers of the 27B in w40 without the cache: upstream, recommended setting, recommended setting without MTP, upstream without MTP. (2) the 35B part of w40 again with a 64 GiB prompt cache
cd ~/p100-opt; . ./g2env.sh; mkdir -p results/w41; export WAITN=900 PRE="taskset -c 0-9,11-19"; B27=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf
C="-sm tensor -c 131072 -ub 4096 -b 8192"; M="--spec-type draft-mtp --spec-draft-n-max 2"
one(){ echo "== $1"; MODEL=$B27 ./g2srv.sh w41 $1 $2 "$3" "$4" askbad.py results/w40/bad27.json 2>&1; }
one up base X=0 "$C $M"
one new ckget "$E0 LLAMA_CKPT_TAIL=128" "$C $M"
one new-nomtp ckget "$E0 LLAMA_CKPT_TAIL=128" "$C"
one up-nomtp base X=0 "$C"
./g2srv.sh w41 m35 ckget "$E0 LLAMA_CKPT_TAIL=128" "$A0 --lazy-mode off -ub 1344 -b 2688 --cache-ram 65536" soak3.py 20 320000 2>&1
echo "ALL DONE"
