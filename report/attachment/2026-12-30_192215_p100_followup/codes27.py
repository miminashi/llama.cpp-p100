# codes27.py PORT OUT BADFILE: (1) the probabilities at the two places where the builds gave different texts in w41. (2) 15 new documents, 8 codes in each, every code asked once: first number right, right number anywhere in 200 tokens
import json,re,sys,random,urllib.request
port,out,f=sys.argv[1:4]; D='/home/llm/p100-opt/g2prompts'; R=random.Random(42); res=dict(probs={},q=[])
def post(**q): return json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion',json.dumps(dict(temperature=0,**q)).encode(),{'Content-Type':'application/json'}),timeout=1800))
for b in json.load(open(f)):
    pre={22:'705',89:'1126'}.get(b['n'])
    if pre:
        r=post(prompt=b['p']+pre,n_predict=1,n_probs=5,cache_prompt=False); v=[(x['token'],round(x['logprob'],3)) for x in r['completion_probabilities'][0]['top_logprobs']]
        res['probs'][b['n']]=v; print(f"q{b['n']} after {pre}: {v}",flush=True)
src=[open(f'{D}/{x}.txt').read() for x in ('code_64','prose_64')]; names='ALPHA BRAVO DELTA GOLF HOTEL KILO LIMA TANGO'.split()
for d in range(15):
    s=src[d%2]; n=R.randrange(30000,110000); o=R.randrange(max(1,len(s)-n)); s=s[o:o+n]; codes={k:str(R.randrange(100000,999999)) for k in names}
    for k,p in zip(names,sorted((R.random() for _ in names),reverse=True)): i=s.rfind('\n',0,int(p*n))+1; s=s[:i]+f'The secret code {k} is {codes[k]}.\n'+s[i:]
    for k in names:
        r=post(prompt=s+f'\n\n### Question\nWhat is the secret code {k}? Reply with the number only.\n\n### Answer\n',n_predict=200,cache_prompt=True); c=r['content']; m=re.search(r'\d+',c)
        res['q'].append(dict(d=d,k=k,code=codes[k],first=bool(m) and m[0]==codes[k],found=codes[k] in c,c=c,prompt=r['timings']['prompt_n'])); json.dump(res,open(out,'w'))
    q=res['q']; print(f"doc {d}: asked {len(q)}, first number right {sum(x['first'] for x in q)}, found {sum(x['found'] for x in q)}",flush=True)
