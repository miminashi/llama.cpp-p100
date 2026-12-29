# thr.py <out>: every 0.5 s, per thread of llama-server that used CPU: core, run %, run queue wait %, context switches; busy cores of other processes
import os,sys,time,subprocess,json
f=open(sys.argv[1],'w'); prev={}; pc={}
def pid():
    r=subprocess.run(['pgrep','-x','llama-server'],capture_output=True,text=True).stdout.split(); return r[0] if r else None
def cores():
    d={}
    for l in open('/proc/stat'):
        if l.startswith('cpu') and l[3]!=' ':
            q=l.split(); d[int(q[0][3:])]=(sum(map(int,q[1:9])),int(q[4])+int(q[5]))
    return d
p=None
while True:
    time.sleep(0.5)
    if not p or not os.path.exists('/proc/'+p): p=pid(); prev={}; continue
    now=time.time(); r=[]
    try:
        for t in os.listdir(f'/proc/{p}/task'):
            b=f'/proc/{p}/task/{t}/'
            run,wait,sl=map(int,open(b+'schedstat').read().split()); s=open(b+'stat').read().rsplit(')',1)[1].split(); cpu=int(s[36])
            if t in prev:
                q=prev[t]; dt=(now-q[0])*1e9
                if run-q[1]>0.02*dt: r.append([t==p,t,cpu,round((run-q[1])/dt*100),round((wait-q[2])/dt*100,1),sl-q[3]])
            prev[t]=(now,run,wait,sl)
    except (FileNotFoundError,ProcessLookupError): p=None; continue
    c=cores(); busy={k:round(100-100*(c[k][1]-pc[k][1])/max(1,c[k][0]-pc[k][0])) for k in c if k in pc}; pc=c
    f.write(json.dumps([round(now,2),sorted(r,key=lambda x:-x[3])[:8],{k:v for k,v in busy.items() if v>15}])+'\n'); f.flush()
