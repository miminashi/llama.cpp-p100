import re,glob,os,collections
a=re.compile(r'\x1b\[[0-9;]*m'); B='/tmp/claude-1000/s/953356803067/scratchpad/audit/'
def cases(fs):
    o={}
    for f in fs:
        for l in a.sub('',open(f,errors='replace').read()).splitlines():
            m=re.match(r'^  (MUL_MAT\(.*\)): (.*)$',l)
            if m:o[m[1]]=m[2][-25:]
    return o
F=B+'final/results/ops/'
A=cases([F+'per14/MUL_MAT.log']); M=cases(glob.glob(F+'per14b/step14-MM-*.log')); BA=cases([B+'srv/per/base-MUL_MAT.log']); BM=cases(glob.glob(F+'per14b/base-MM-*.log'))
print('new all-in-one',len(A),'per type',len(M),'union',len(set(A)|set(M)),'| base',len(BA),len(BM),len(set(BA)|set(BM)))
def kv(d): return collections.Counter((re.search('type_a=(\w+)',k)[1],re.search('k_v=(\d+)',k)[1]!='0',v.split()[0]) for k,v in d.items() if 'k_v=0' not in k or 'nvfp4' in k)
print('k_v!=0 or nvfp4, all-in-one',kv(A)); print('per type',kv(M))
print('per-type new vs base set diff', len(set(M)-set(BM)), len(set(BM)-set(M))); print([k[:110] for k in sorted(set(M)-set(BM))][:12])
print('last case', list(A)[-1])
