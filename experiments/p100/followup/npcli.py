# npcli.py PORT OUT CLIENTS: every client sends its own questions about its own ~2k token text at the same time, total speed
import json,sys,time,threading,urllib.request
port,out,cl=sys.argv[1:4]; D='/home/llm/p100-opt/g2prompts'
T=[open(f'{D}/{k}_32.txt').read() for k in ('code','prose')]
Q=["Summarize the text above.","Write a C function that parses a comma-separated list of integers.","List the main points above as bullets.","Explain step by step how a hash table works."]
name=out.split('/')[-1][:-5]; res=[]
def ask(p,n):
    q=dict(prompt=p,n_predict=n,temperature=0,cache_prompt=False,ignore_eos=True)
    return json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion',json.dumps(q).encode(),{'Content-Type':'application/json'}),timeout=600))
def text(c,i): t=T[c%2]; o=(c*2+i)*8000; return f'{t[o:o+8000]}\n\n### Question\n{Q[(c+i)%4]}\n\n### Answer\n'
ask('Hello',8)
for n in [int(x) for x in cl.split(',')]:
    r=[]
    def run(c):
        for i in range(2): r.append(ask(text(c,i),256)['timings'])
    t0=time.time(); th=[threading.Thread(target=run,args=(c,)) for c in range(n)]
    [x.start() for x in th]; [x.join() for x in th]; w=time.time()-t0
    s=lambda f:sum(x.get(f,0) for x in r); res.append(dict(n=n,wall=w,t=r)); json.dump(res,open(out,'w'))
    print(f"{name} clients {n}: wall {w:.1f} s, output {s('predicted_n')/w:.1f} t/s total, each {1000*s('predicted_n')/s('predicted_ms'):.1f} t/s, prompt tokens {s('prompt_n')}, acc {s('draft_n_accepted')/max(s('draft_n'),1):.3f}, ok {len(r)}/{2*n}",flush=True)
