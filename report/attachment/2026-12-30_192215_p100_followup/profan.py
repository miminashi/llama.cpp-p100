# profan.py <file> [cycles]: inclusive time per function (symbols from nm, static functions included)
import sys,subprocess,bisect,collections
maps=[];S=[]
for l in open(sys.argv[1]):
    if l[0]=='M':
        p=l.split(); a,b=[int(x,16) for x in p[1].split('-')]; maps.append((a,b,int(p[3],16),p[6] if len(p)>6 else '?'))
    else: S.append([int(x,16) for x in l.split()[1:]])
sy={}
def syms(f):
    if f not in sy:
        r=[]
        for o in (['-C'],['-C','-D']):
            for l in subprocess.run(['nm']+o+['--defined-only',f],capture_output=True,text=True).stdout.splitlines():
                q=l.split(' ',2)
                if len(q)==3 and q[1] in 'tTwWiu': r.append((int(q[0],16),q[2]))
        sy[f]=sorted(set(r))
    return sy[f]
base={}
for a,b,o,f in maps: base.setdefault(f,a-o)
import functools
@functools.lru_cache(None)
def name(x):
    for a,b,o,f in maps:
        if a<=x<b:
            if not f.startswith('/'): return f
            v=x-a+o; r=syms(f)
            i=bisect.bisect(r,(v,'\xff'))-1; s=f.split('/')[-1][:18]
            return (r[i][1].split('(')[0][-70:] if i>=0 else hex(v))+' ['+s+']'
    return '?'
inc=collections.Counter();leaf=collections.Counter();N=len(S)
for s in S:
    ns=[name(x) for x in s]
    for k in set(ns): inc[k]+=1
    leaf[ns[0]]+=1
ms=float(sys.argv[2]) if len(sys.argv)>2 else 100
print("samples",N,"-> shown as ms per cycle of",ms,"ms")
for k,v in inc.most_common(75): print(f"{v/N*ms:7.2f} {leaf[k]/N*ms:7.2f}  {k}")
