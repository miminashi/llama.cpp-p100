# replay40.py PORT OUT: all the 109 questions of the 27B in w40 in the same order, 200 tokens, with the cache. The prompts do not depend on the answers, so no build has an advantage
import json,re,sys,urllib.request
port,out=sys.argv[1:3]
r=json.load(open("results/w40/m27.json")); s=open("soak3.py").read()
pre=s.split("def ask(")[0].replace("sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4])","0,0,30,200000")
body=s.split("\nn=0\n")[1]
g={}; exec(pre,g); g.update(rec=r,n=0,P=[])
loop=body.split("    k=R.choice(names)")[0].replace("while time.time()-t0<mins*60:","while n<len(rec):")+'''    k=R.choice(names); q=f'\\n\\n### Question\\nWhat is the secret code {k}? Reply with the number only.\\n\\n### Answer\\n'; base=d['text']+''.join(d['turns'])+q
    x=rec[n]; assert x['doc']==d['id'] and x['act']==act,(n,x['doc'],d['id'],act); ok=d['codes'][k] in x['c']; assert ok==x['ok']
    P.append((base,d['codes'][k],d['id'],act))
    d['turns'].append(q+d['codes'][k]+'\\n'); n+=1
'''
exec(loop,g); res=[]
for i,(p,code,d,act) in enumerate(g["P"]):
    x=json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion',json.dumps(dict(prompt=p,n_predict=200,temperature=0,cache_prompt=True)).encode(),{'Content-Type':'application/json'}),timeout=1800))
    c=x['content']; m=re.search(r'\d+',c); res.append(dict(d=d,act=act,code=code,first=bool(m) and m[0]==code,found=code in c,c=c,prompt=x['timings']['prompt_n'])); json.dump(res,open(out,'w'))
    if not res[-1]['first'] or i%20==19: print(f"{i+1} asked, first number right {sum(y['first'] for y in res)}, found {sum(y['found'] for y in res)}"+('' if res[-1]['first'] else f"; doc {d} {act} code {code}: {c[:60]!r}"),flush=True)
