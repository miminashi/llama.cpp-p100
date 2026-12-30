# soak.py PORT OUT MINUTES: repeats the same long prompts and compares text, speed and VRAM
import json,sys,time,subprocess,urllib.request
port,out,mins=sys.argv[1],sys.argv[2],float(sys.argv[3]); D='/home/llm/p100-opt/g2prompts'; res=[]; ref={}; t0=time.time(); n=0
def ask(p,k):
    q=dict(prompt=p,n_predict=k,temperature=0,cache_prompt=False,ignore_eos=True)
    return json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion',json.dumps(q).encode(),{'Content-Type':'application/json'}),timeout=1800))
while time.time()-t0<mins*60:
    line=[]
    for f in ('code_32','prose_64','code_120'):
        r=ask(open(f'{D}/{f}.txt').read()+'\n\n### Question\nSummarize the text above.\n\n### Answer\n',256); t=r['timings']; same=ref.setdefault(f,r['content'])==r['content']
        res.append(dict(n=n,f=f,t=t,same=same)); json.dump(res,open(out,'w')); line.append(f"{f} {t['prompt_per_second']:.0f}/{t['predicted_per_second']:.1f}{'' if same else ' DIFF'}")
    v=subprocess.run(['nvidia-smi','--query-gpu=memory.used,temperature.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.replace('\n',' | ')
    rss=subprocess.run("ps -o rss= -C llama-server",shell=True,capture_output=True,text=True).stdout.strip()
    print(f"round {n} {(time.time()-t0)/60:.0f} min: "+', '.join(line)+f"; VRAM,temp {v}; RSS {int(rss)//1024} MiB",flush=True); n+=1
