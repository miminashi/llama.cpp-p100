#!/bin/bash
# w42.sh: 27B, 120 new questions with codes (codes27.py): recommended setting, upstream, and upstream with another batch size as a measure of the normal spread
cd ~/p100-opt; . ./g2env.sh; mkdir -p results/w42; export WAITN=900 PRE="taskset -c 0-9,11-19" MODEL=$HOME/models/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf
C="-sm tensor -c 131072 --spec-type draft-mtp --spec-draft-n-max 2"
one(){ echo "== $1"; ./g2srv.sh w42 $1 $2 "$3" "$C $4" codes27.py results/w40/bad27.json 2>&1; }
one new ckget "$E0 LLAMA_CKPT_TAIL=128" "-ub 4096 -b 8192 --cache-ram 65536"
one up base X=0 "-ub 4096 -b 8192"
one up512 base X=0 "-ub 512 -b 2048"
python3 -I - <<'P'
import json
from math import comb
T={k:json.load(open(f"results/w42/{k}.json"))["q"] for k in ("new","up","up512")}
for a,b in (("new","up"),("up512","up"),("new","up512")):
    for f in ("first","found"):
        x=sum(not p[f] and q[f] for p,q in zip(T[a],T[b])); y=sum(p[f] and not q[f] for p,q in zip(T[a],T[b])); n=x+y
        print(f"{a} vs {b}, {f}: wrong only in {a} {x}, only in {b} {y}, p = {min(1,2*sum(comb(n,i) for i in range(min(x,y)+1))/2**n) if n else 1:.3f}; same texts {sum(p['c']==q['c'] for p,q in zip(T[a],T[b]))}/{len(T[a])}")
P
echo "ALL DONE"
