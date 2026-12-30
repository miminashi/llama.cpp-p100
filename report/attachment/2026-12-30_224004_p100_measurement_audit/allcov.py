# allcov.py <case list> <log dirs...>: finds test cases of the full list that no log reaches, per build
import re,sys,glob,os,collections
a=re.compile(r'\x1b\[[0-9;]*m'); W=collections.Counter()
for l in open(sys.argv[1]):
    c=l.rstrip('\n').split('\t'); W[c[1]+'('+c[2]+')']+=1
print('cases in the list',sum(W.values()),'unique',len(W)); X={}
for b in ('base','new'):
    st={}
    for d in sys.argv[2:]:
        for f in glob.glob(d+'/**/'+b+'-*.log',recursive=True):
            for l in a.sub('',open(f,errors='replace').read()).splitlines():
                m=re.match(r'^  ([^(]+\(.*\)): (.*)$',l)
                if m: st.setdefault(m[1],set()).add('ok' if m[2].endswith('OK') else 'unsup' if 'not supported' in m[2] else 'FAIL' if m[2].endswith('FAIL') else 'aborted')
    miss=[k for k in W if k not in st]; X[b]=st
    print(b,'seen',len(st),dict(collections.Counter('/'.join(sorted(v)) for v in st.values())),'| in list, not seen',len(miss),dict(collections.Counter(k.split('(')[0] for k in miss)),'| seen, not in list',dict(collections.Counter(k.split('(')[0] for k in st if k not in W)))
    for k in miss[:40]: print('   ',k)
print('ok in base, not in new',sum('ok' in v and 'ok' not in X['new'].get(k,()) for k,v in X['base'].items()),'| ok only in new',dict(collections.Counter(k.split('(')[0] for k,v in X['new'].items() if 'ok' in v and 'ok' not in X['base'].get(k,()))))
