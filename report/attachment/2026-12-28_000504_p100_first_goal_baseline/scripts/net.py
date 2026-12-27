import sqlite3,statistics as S
R='/home/llm/p100-opt/results/prof/'
for t,k in (('T4-m10-tg','ar_flat'),('T4-tg','AllReduce_f32'),('T4-m10-pp','AllReduce_bf16')):
    c=sqlite3.connect(f'file:{R}{t}.sqlite?mode=ro',uri=True)
    q=c.execute("select k.deviceId,k.start,k.end from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName where s.value like ? order by k.start",('%'+k+'%',)).fetchall()
    d={}
    for g,a,b in q: d.setdefault(g,[]).append((a,b))
    n=[len(v) for v in d.values()]; m=min(n)
    mn=[min((v[i][1]-v[i][0])/1e3 for v in d.values()) for i in range(m)]; av=[sum((v[i][1]-v[i][0])/1e3 for v in d.values())/len(d) for i in range(m)]
    half=slice(m//2,None)
    print(t,k,'per gpu',n,'mean %.1f us, net(min rank) median %.1f mean %.1f us'%(S.mean(av[half]),S.median(mn[half]),S.mean(mn[half])))
    # gpu busy fraction over last half of the run
    e=c.execute("select max(end) from CUPTI_ACTIVITY_KIND_KERNEL").fetchone()[0]
    a0=d[min(d)][m//2][0]
    for g in d: print('   gpu',g,'busy %.0f%%'%(100*c.execute("select sum(end-start) from CUPTI_ACTIVITY_KIND_KERNEL where deviceId=? and start>=?",(g,a0)).fetchone()[0]/(e-a0)),end='')
    print()
