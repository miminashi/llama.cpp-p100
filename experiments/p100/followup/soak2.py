# soak2.py PORT OUT MINUTES: real use with the prompt cache for a long time. Per round: a new 32k document (fills the prompt cache), then back to two fixed documents with a question and a second turn. Compares the texts of the fixed documents with round 1, speed, VRAM and RAM
import json,sys,time,subprocess,urllib.request
port,out,mins=sys.argv[1],sys.argv[2],float(sys.argv[3]); D='/home/llm/p100-opt/g2prompts'; res=[]; ref={}; t0=time.time(); n=0
T={f:open(f'{D}/{f}.txt').read() for f in ('code_32','prose_32')}; Q='\n\n### Question\nSummarize the text above.\n\n### Answer\n'; Q2='\n\n### Question\nWhat is the weakest part of it, and why?\n\n### Answer\n'
def ask(p,k,key):
    q=dict(prompt=p,n_predict=k,temperature=0,cache_prompt=True,ignore_eos=True); a=time.time()
    r=json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion',json.dumps(q).encode(),{'Content-Type':'application/json'}),timeout=1800)); t=r['timings']; w=time.time()-a-t['predicted_ms']/1000
    same=True if key is None or n==0 else ref.setdefault(key,r['content'])==r['content']
    res.append(dict(n=n,key=key,t=t,wait=w,same=same)); json.dump(res,open(out,'w')); return r['content'],f"{key or 'new'} wait {w:.1f} s ({t['prompt_n']}) {t['predicted_per_second']:.1f} t/s{'' if same else ' DIFF'}"
while time.time()-t0<mins*60:
    line=[ask(f'Copy number {n}.\n'+T['code_32' if n%2 else 'prose_32']+Q,128,None)[1]]
    for f in T:
        c,s=ask(T[f]+Q,256,f); line.append(s); line.append(ask(T[f]+Q+c+Q2,256,f+'+')[1])
    v=subprocess.run(['nvidia-smi','--query-gpu=memory.used,temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.replace('\n',' | ')
    rss=subprocess.run("ps -o rss= -C llama-server",shell=True,capture_output=True,text=True).stdout.split()
    print(f"round {n} {(time.time()-t0)/60:.0f} min: "+', '.join(line)+f"; VRAM,temp {v}; RSS {sum(map(int,rss))//1024} MiB",flush=True); n+=1
