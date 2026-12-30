# arseg.py <sqlite>: kernel time per GPU outside the allreduce, per batch, and the time from the end of one allreduce to the start of the next
import sqlite3,sys,collections
c=sqlite3.connect(sys.argv[1]); nm=dict(c.execute("select id,value from StringIds"))
ev=collections.defaultdict(list)
for d,s,e,k in c.execute("select deviceId,start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start"): ev[d].append((s,e,nm[k]))
P=int(sys.argv[2]) if len(sys.argv)>2 else 80
D=sorted(ev); seg={}
for d in D:
    L=[[]]
    for x in ev[d]:
        if 'ar_flat' in x[2]: L[-1].append(x); L.append([])
        else: L[-1].append(x)
    seg[d]=L
n=min(len(v) for v in seg.values())-1; N=n/P
t={d:collections.Counter() for d in D}
for d in D:
    for L in seg[d][:n]:
        for s,e,k in L: 
            if 'ar_flat' not in k: t[d][k]+=e-s
tot=collections.Counter()
for d in D: tot.update(t[d])
print("collectives per batch",P,"batches",N); print("%-28s"%"us per batch",*["GPU%d"%d for d in D])
print("%-28s"%"all kernels",*["%6.0f"%(sum(t[d].values())/N/1e3) for d in D])
for k,_ in sorted(tot.items(),key=lambda kv:-(max(t[d][kv[0]] for d in D)-min(t[d][kv[0]] for d in D)))[:12]: print("%-28s"%k,*["%6.0f"%(t[d][k]/N/1e3) for d in D])
# lateness by position in the batch
late=collections.defaultdict(lambda:collections.Counter()); sk=collections.Counter()
for i in range(P,n):
    st=[(seg[d][i][-1][0],d) for d in D]; m=max(st); late[i%P][m[1]]+=1; sk[i%P]+=m[0]-min(st)[0]
print("largest skew by position (pos: mean us, last GPU share)")
for p,v in sk.most_common(14): q=sum(late[p].values()); print(p,"%.0f us"%(v/q/1e3),{d:round(late[p][d]/q,2) for d in D},"kernels on the last segment:",collections.Counter(k for _,_,k in seg[3][P*3+p][:-1]).most_common(4))
