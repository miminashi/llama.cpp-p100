# arwait.py <sqlite>: splits the flat allreduce kernel time into waiting for the last GPU and the work after it, and names the kernels before the late GPU
import sqlite3,sys,collections
c=sqlite3.connect(sys.argv[1]); nm=dict(c.execute("select id,value from StringIds"))
ev=collections.defaultdict(list)
for d,s,e,k in c.execute("select deviceId,start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start"): ev[d].append((s,e,nm[k]))
ar={d:[(s,e,i) for i,(s,e,k) in enumerate(v) if 'ar_flat' in k] for d,v in ev.items()}
print({d:len(v) for d,v in ar.items()}); n=min(len(v) for v in ar.values()); D=sorted(ar)
ok=0; wait=collections.Counter(); dur=collections.Counter(); last=collections.Counter(); work=0; bad=0; ws=[]
for i in range(n):
    x=[ar[d][i] for d in D]; ls=max(a[0] for a in x)
    if ls>min(a[1] for a in x): bad+=1; continue
    ok+=1; work+=max(a[1] for a in x)-ls; l=D[[a[0] for a in x].index(ls)]; last[l]+=1; ws.append(ls-min(a[0] for a in x))
    for d,a in zip(D,x): wait[d]+=ls-a[0]; dur[d]+=a[1]-a[0]
print("collectives",ok,"no overlap",bad,"work after the last start %.1f us"%(work/ok/1e3))
for d in D: print("GPU",d,"kernel %.1f us, of it waiting %.1f us, last to arrive %.0f%%"%(dur[d]/ok/1e3,wait[d]/ok/1e3,100*last[d]/ok))
ws.sort(); print("skew us p10/p50/p90",[round(ws[int(ok*q)]/1e3,1) for q in (.1,.5,.9)])
