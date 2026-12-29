# judges.py <outdir>: totals of the clean pairs
import json,sys,os
O='results/'+sys.argv[1]; ok=[l.split() for l in open(O+'/ok')]
V={}
for r,t,k in ok:
    for b in 'bn':
        for x in json.load(open(f'{O}/{b}-r{r}-{t}-t{k}.json')): V.setdefault((x['part'],x['d'],b),[]).append((r,x))
def g(v):
    s=lambda f:sum(x['t'].get(f,0) for _,x in v); return 1000*s('predicted_n')/s('predicted_ms'),s('draft_n_accepted')/s('draft_n'),s('predicted_ms')/(s('predicted_n')-s('draft_n_accepted')),len(v)
for d in ('0','32','64'):
    if ('g',d,'b') not in V: continue
    B,N=V['g',d,'b'],V['g',d,'n']; b,n=g(B),g(N)
    rr=[g([y for y in N if y[0]==r])[0]/g([y for y in B if y[0]==r])[0] for r in sorted({y[0] for y in B})]
    print(f"gen {d:>2}k q{b[3]}/{n[3]}: {b[0]:.2f} -> {n[0]:.2f} t/s x{n[0]/b[0]:.3f} rounds {[round(x,3) for x in rr]} | acc {100*b[1]:.2f} -> {100*n[1]:.2f} ({100*(n[1]-b[1]):+.2f} pt) | cycle {b[2]:.2f} -> {n[2]:.2f} ms x{b[2]/n[2]:.3f}")
A=[g([y for d in ('0','32','64') for y in V.get(('g',d,b),[])]) for b in 'bn']
print(f"acceptance of all {A[0][3]}/{A[1][3]}: {100*A[0][1]:.2f} -> {100*A[1][1]:.2f} ({100*(A[1][1]-A[0][1]):+.2f} pt)")
for d in ('32','64'):
    if ('pp',d,'b') not in V: continue
    m={b:{k:[x['t']['prompt_per_second'] for _,x in V['pp',d,b] if x['k']==k] for k in ('code','prose')} for b in 'bn'}
    a=lambda b:sum(sum(v) for v in m[b].values())/sum(len(v) for v in m[b].values())
    print(f"prompt {d}k: {a('b'):.1f} -> {a('n'):.1f} t/s x{a('n')/a('b'):.3f}",{b:{k:[round(z) for z in v] for k,v in m[b].items()} for b in m})
for d in (0,32768,65536):
    z={b:[json.load(open(f'{O}/{b}-tg{d}-r{r}.json'))[0]['avg_ts'] for r in map(int,(sys.argv[2] if len(sys.argv)>2 else "0,1,2").split(",")) if os.path.exists(f'{O}/{b}-tg{d}-r{r}.json')] for b in 'bn'}
    if z['b'] and z['n']: b,n=[sum(z[k])/len(z[k]) for k in 'bn']; print(f"tg128@{d}: {b:.2f} -> {n:.2f} t/s x{n/b:.3f}",{k:[round(q,2) for q in v] for k,v in z.items()})
