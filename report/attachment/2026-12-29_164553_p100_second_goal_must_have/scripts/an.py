import json,re,os,glob
T=[]
for l in open('results/j1/all.thr'):
    try: T.append(json.loads(l))
    except: pass
R=[]
for s in sorted(glob.glob('results/j1/*.srv'),key=os.path.getmtime):
    b=s[:-4]
    if not os.path.exists(b+'.json'): continue
    L=open(s).read().splitlines(); end=os.path.getmtime(s)
    P=lambda l:(lambda m:int(m[1])*60+int(m[2])+int(m[3])/1000 if m else None)(re.match(r'(\d+)\.(\d+)\.(\d+)\.',l))
    x=[p for p in map(P,L) if p is not None]; off=end-max(x)
    ev=[]
    for l in L:
        m=re.search(r'\|\s+eval time =\s+([\d.]+) ms',l)
        if m: ev.append((P(l)+off-float(m[1])/1000,P(l)+off))
    q=json.load(open(b+'.json')); 
    if len(ev)!=len(q): ev=ev[-len(q):]
    import time
    print('==',os.path.basename(b),time.strftime('%H:%M:%S',time.localtime(end)))
    for (a,e),x in zip(ev,q):
        if x['part']!='g' or x['i']%4 : continue
        m=x['t']; c=m['predicted_ms']/(m['predicted_n']-m['draft_n_accepted']); W=[r for r in T if a+.5<r[0]<e]
        M=[y for r in W for y in r[1] if y[0]]; O={}
        for r in W:
            for y in r[1]:
                if not y[0]: O.setdefault(y[1],[]).append(y)
        n=max(1,len(W)); av=lambda v,i:round(sum(y[i] for y in v)/max(1,len(v)),1)
        B={}
        for r in W:
            for k,v in r[2].items(): B[k]=B.get(k,0)+v
        print(time.strftime('%H:%M:%S',time.localtime(a)),x['d'],x['k'],x['i'],f'cyc {c:.1f}','main',sorted({y[2] for y in M}),av(M,3),av(M,4),av(M,5),'| oth',[(av(v,3),av(v,4),sorted({y[2] for y in v})[:3]) for v in sorted(O.values(),key=lambda v:-sum(y[3] for y in v))[:2]],'busy',{k:round(v/n) for k,v in sorted(B.items(),key=lambda z:-z[1])[:6]})
