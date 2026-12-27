import csv,sys,re,collections,glob
d='/home/llm/p100-opt/results/prof/'
n={'L2-tg':65,'T4-tg':65,'T4-m10-tg':65,'L2-pp':2,'T4-m10-pp':2}
for t,k in n.items():
    for f in sorted(glob.glob(d+t+'*.csv')):
        rows=list(csv.reader(l for l in open(f) if l.strip()))
        h=next((i for i,r in enumerate(rows) if any('Total Time' in c for c in r)),None)
        if h is None: continue
        H=rows[h]; tt=next(i for i,c in enumerate(H) if 'Total Time' in c); it=next(i for i,c in enumerate(H) if c in('Instances','Num Calls','Count')); nm=len(H)-1 if 'Name' in H[-1] else H.index('Name') if 'Name' in H else H.index('Operation')
        a=collections.defaultdict(lambda:[0,0]); 
        for r in rows[h+1:]:
            if len(r)<=nm: continue
            s=re.sub(r'\(.*','',re.sub(r'\(anonymous namespace\)::','',r[nm])) if 'kern' in f else r[nm]
            a[s[:95]][0]+=float(r[tt]); a[s[:95]][1]+=int(r[it])
        T=sum(v[0] for v in a.values()); N=sum(v[1] for v in a.values())
        print(f"\n== {f.split('/')[-1]}  total {T/1e6/k:.2f} ms/unit  calls {N/k:.0f}/unit (summed over GPUs)")
        for s,v in sorted(a.items(),key=lambda x:-x[1][0])[:16 if 'kern' in f else 7]: print(f"  {v[0]/1e6/k:8.3f} ms {v[1]/k:7.0f}  {s}")
