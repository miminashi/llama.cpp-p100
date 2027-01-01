# soak3.py PORT OUT MINUTES MAXCHARS: is the state that comes back from the prompt cache and the checkpoints right? Documents of random length, 3 random codes in each. Random steps: go to a document and ask for one code, go on with the chat, or drop the last turn and ask again.
# A wrong answer is asked again without the cache: wrong only with the cache = the reused state is suspect
import json,sys,time,random,subprocess,urllib.request
port,out,mins,maxc=sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4]); D='/home/llm/p100-opt/g2prompts'; R=random.Random(7); t0=time.time(); res=[]; docs=[]
src=[open(f'{D}/{f}.txt').read() for f in ('code_32','prose_32')]; names=['ALPHA','BRAVO','DELTA']
def new():
    s=R.choice(src); n=int(R.uniform(0.03,1)*maxc); s=(s*(n//len(s)+2))[(o:=R.randrange(len(s))):o+n]; codes={k:str(R.randrange(100000,999999)) for k in names}
    for k,p in zip(names,sorted((R.random() for _ in names),reverse=True)): i=s.rfind('\n',0,int(p*n))+1; s=s[:i]+f'The secret code {k} is {codes[k]}.\n'+s[i:]
    return dict(id=len(docs),text=s,codes=codes,turns=[])
def ask(p,cache=True):
    q=dict(prompt=p,n_predict=32,temperature=0,cache_prompt=cache); a=time.time()
    r=json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion',json.dumps(q).encode(),{'Content-Type':'application/json'}),timeout=1800)); return r['content'],r['timings'],time.time()-a
n=0
while time.time()-t0<mins*60:
    if len(docs)<3 or R.random()<0.12: docs.append(new()); d=docs[-1]; act='new'
    else:
        d=R.choice(docs[-8:]); act=R.choice(('next','redo')) if d['turns'] else 'next'
        if act=='redo': d['turns'].pop()
    k=R.choice(names); base=d['text']+''.join(d['turns'])+f'\n\n### Question\nWhat is the secret code {k}? Reply with the number only.\n\n### Answer\n'
    c,t,w=ask(base); ok=d['codes'][k] in c; ref=None
    if not ok: ref=d['codes'][k] in ask(base,False)[0]
    d['turns'].append(base[len(d['text']+''.join(d['turns'])):]+d['codes'][k]+'\n'); n+=1
    res.append(dict(doc=d['id'],act=act,ok=ok,ref=ref,wait=w,prompt=t['prompt_n'],cached=t.get('cache_n'),total=t['prompt_n']+(t.get('cache_n') or 0),c=c)); json.dump(res,open(out,'w'))
    if not ok or n%20==0: print(f"{(time.time()-t0)/60:.0f} min, {n} asked, {sum(x['ok'] for x in res)} right; doc {d['id']} {act} {t['prompt_n']}+{t.get('cache_n')} ok={ok} without cache={ref} {'' if ok else repr(c[:80])}",flush=True)
c=[x for x in res if (x['cached'] or 0)>0]
print(f"asked {n}, documents {len(docs)}, right {sum(x['ok'] for x in res)}; with reused state {len(c)}, right {sum(x['ok'] for x in c)}; wrong only with the cache {sum(x['ref'] is True for x in res)}; longest {max(x['total'] for x in res)} tokens")
