# askbad.py PORT OUT FILE: the questions with a wrong answer in w40, without the cache, 200 tokens. The answer part and the full text are kept
import json,sys,urllib.request
port,out,f=sys.argv[1:4]; res=[]
for b in json.load(open(f)):
    if b['n'] not in (22,84,89,106,12,57,97): continue
    r=json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion',json.dumps(dict(prompt=b['p'],n_predict=200,temperature=0,cache_prompt=False)).encode(),{'Content-Type':'application/json'}),timeout=1800))
    c=r['content']; res.append(dict(n=b['n'],c=c)); json.dump(res,open(out,'w')); print(f"q{b['n']} code {b['code']} found={b['code'] in c} tokens {r['timings']['predicted_n']}: {c[:60]!r}",flush=True)
