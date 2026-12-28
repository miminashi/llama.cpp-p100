# cyc2.py <sqlite> [n]: device 0 timeline of the last MTP cycles split at the big kernels gaps; one line per GPU burst (idle gap > 150 us)
import sqlite3,sys,collections
c=sqlite3.connect(sys.argv[1]); n=int(sys.argv[2]) if len(sys.argv)>2 else 40; gap=float(sys.argv[3])*1e3 if len(sys.argv)>3 else 150e3
nm=dict(c.execute("select id,value from StringIds"))
ev=[(s,e,nm[k]) for s,e,k in c.execute("select start,end,shortName from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=0")]
ck={1:'HtoD',2:'DtoH',8:'DtoD',10:'PtoP'}
ev+=[(s,e,f"cpy_{ck.get(k,k)}_{'big' if b>200000 else 'small'}") for s,e,k,b in c.execute("select start,end,copyKind,bytes from CUPTI_ACTIVITY_KIND_MEMCPY where deviceId=0")]
ev.sort(); seg=[]; end=None
for s,e,k in ev:
    if end is None or s-end>gap: seg.append([s,e,collections.Counter(),s-(end or s),0])
    seg[-1][1]=max(seg[-1][1],e); seg[-1][4]+=e-max(s,end or s) if e>(end or 0) else 0; end=max(end or e,e); seg[-1][2][k]+=1
t0=seg[0][0]
for s,e,d,g,b in seg[-n-8:-8]:
    print(f"t {(s-t0)/1e6:9.2f} gap {g/1e3:6.0f} run {(e-s)/1e3:6.0f} busy {b/1e3:6.0f} us n {sum(d.values()):4d} ar {d.get('ggml_cuda_ar_flat_kernel',0):3d} {dict((k,v) for k,v in d.items() if k.startswith('cpy'))}")
