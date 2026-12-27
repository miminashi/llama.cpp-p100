#!/bin/bash
# usage: mtp.sh <outdir> <tag> <build> <gpus> "<env>" <server args...> ; fixed prompts (code, prose), temp 0, 384 tokens, 2 rounds
O=~/p100-opt/results/$1; T=$2; B=$3; G=$4; E=$5; shift 5; mkdir -p $O
M=$HOME/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
PORT=${PORT:-18080}
env $E CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G ~/p100-opt/$B/build/bin/llama-server -m $M -ngl 99 -fa on -c 16384 -np 1 --host 127.0.0.1 --port $PORT "$@" > $O/$T.srv 2>&1 & P=$!
for i in $(seq 200); do [ $(nvidia-smi -i $G --query-gpu=temperature.gpu --format=csv,noheader | sort -n | tail -1) -le 60 ] && break; sleep 3; done
(while sleep 2; do t=$(nvidia-smi -i $G --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader,nounits); echo "$t" >> $O/$T.smi; [ $(echo "$t" | cut -d, -f1 | sort -n | tail -1) -ge 80 ] && { echo "$T HOT, stopped"; kill $P; break; }; done) & W=$!
trap 'kill $W $P 2>/dev/null; wait $P 2>/dev/null' EXIT
for i in $(seq 90); do curl -sf 127.0.0.1:$PORT/health >/dev/null && break; kill -0 $P 2>/dev/null || { echo "$T server died"; tail -15 $O/$T.srv; exit 1; }; sleep 2; done
python3 -I - $PORT $O $T <<'P'
import sys,json,urllib.request
port,o,t=sys.argv[1:]
pr={'code':'Write a Python module implementing an LRU cache, a TTL cache and a thread-safe wrapper, with docstrings and unit tests.',
    'prose':'Explain in detail how the Roman road network was planned, built and maintained, and how it shaped trade.'}
out=[]
for r in range(3):
    for k,p in pr.items():
        b={'messages':[{'role':'user','content':p}],'temperature':0,'max_tokens':384,'cache_prompt':False}
        q=urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',json.dumps(b).encode(),{'Content-Type':'application/json'})
        d=json.load(urllib.request.urlopen(q,timeout=300)); x=d['timings']; m=d['choices'][0]['message']
        x['text']=(m.get('reasoning_content') or '')+(m.get('content') or ''); x['k']=k; x['r']=r; out.append(x)
json.dump(out,open(f'{o}/{t}.mtp.json','w'))
for k in pr:
    v=[x for x in out if x['k']==k and x['r']>0]
    a=sum(x.get('draft_n_accepted',0) for x in v); n=sum(x.get('draft_n',0) for x in v)
    print(f"{t:26} {k:6} {sum(x['predicted_per_second'] for x in v)/len(v):7.2f} t/s  accept {a}/{n}={a/max(n,1):.3f}  | {v[0]['text'][:60]!r}")
P
