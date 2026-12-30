# opsum.py <dir>: counts test-backend-ops logs named <build>-<name>.log by case lines, and compares the builds base and new
import re,sys,glob,os,collections
O=sys.argv[1]; a=re.compile(r'\x1b\[[0-9;]*m'); D={}; U={}
for f in glob.glob(O+'/*.log'):
    b,n=os.path.basename(f)[:-4].split('-',1); s=a.sub('',open(f,errors='replace').read()); c={}
    for l in s.splitlines():
        m=re.match(r'^  ([^(]+\(.*\)): (.*)$',l)
        if m: r=m[2]; c.setdefault(m[1],[]).append('ok' if r.endswith('OK') else 'unsup' if 'not supported' in r else 'fail' if r.endswith('FAIL') else 'other')
    k=collections.Counter(x for v in c.values() for x in v); m=re.search(r'(\d+)/(\d+) tests passed',s); rc=int(open(f[:-4]+'.rc').read())
    st=('TIMEOUT' if rc==124 else 'ABORT' if rc>=128 or not m and 'no test case' not in s else 'FAIL' if k['fail'] or k['other'] or m and m[1]!=m[2] else 'none' if not m else 'zero run' if m[2]=='0' else 'pass' if rc==0 else 'rc%d'%rc)
    if st=='pass' and int(m[2])!=k['ok']: st='COUNT MISMATCH'
    D[b,n]=(st,k,c)
for b in ('base','new'):
    X={n:v for (q,n),v in D.items() if q==b}; t=collections.Counter()
    for v in X.values(): t.update(v[1])
    st=collections.defaultdict(list)
    for n,v in X.items(): st[v[0]].append(n)
    print(b,'runs',len(X),{s:len(v) for s,v in st.items()},'cases',dict(t))
    for s,v in st.items():
        if s!='pass': print('  ',s,len(v),*(sorted(v)[:40]))
    u=collections.defaultdict(set)
    for v in X.values():
        for q,r in v[2].items(): u[q]|=set(r)
    print('   unique cases',len(u),collections.Counter('/'.join(sorted(r)) for r in u.values()))
    U[b]=u
print('ok in base, not ok in new:',[q for q in U['base'] if 'ok' in U['base'][q] and 'ok' not in U['new'].get(q,())][:20])
print('ok only in new:',collections.Counter(q.split('(')[0] for q in U['new'] if 'ok' in U['new'][q] and q not in U['base']))
