# leak.py PORT OUT x: growth of the resident memory of llama-server for prompts and for generation
import json,sys,subprocess,urllib.request
port,out=sys.argv[1:3]; name=out.split('/')[-1][:-5]; T=open('/home/llm/p100-opt/g2prompts/code_32.txt').read(); R=[]
def rss(): return int(subprocess.run("ps -o rss= -C llama-server",shell=True,capture_output=True,text=True).stdout)/1024
def ask(p,k):
    q=dict(prompt=p,n_predict=k,temperature=0,cache_prompt=False,ignore_eos=True)
    return json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion',json.dumps(q).encode(),{'Content-Type':'application/json'}),timeout=1800))['timings']
def series(label,p,k,n):
    v=[]
    for i in range(n): t=ask(p,k); v.append(round(rss(),1))
    d=[round(b-a,1) for a,b in zip(v,v[1:])]; R.append((label,v)); json.dump(R,open(out,'w')); print(f"{name} {label}: prompt {t['prompt_n']} gen {t['predicted_n']} RSS {v[0]:.0f} -> {v[-1]:.0f} MiB, growth per request {d}",flush=True)
series('prompt 32k',T,1,6); series('generation 1k',T[:400],1024,6); series('short request',T[:400],1,30)
