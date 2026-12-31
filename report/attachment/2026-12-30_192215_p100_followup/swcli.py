# swcli.py PORT OUT ROUND: switch between 4 texts and come back. Prints the wait before the first token as the client sees it (wall time - generation), so it includes the save and the restore of the prompt cache
import json,sys,time,urllib.request
port,out,r=sys.argv[1],sys.argv[2],int(sys.argv[3]); D='/home/llm/p100-opt/g2prompts'; res=[]; n=out.split('/')[-1][:-5]
Q=["Summarize the text above.","What is the most important part above, and why?","Give ten questions that the text above answers.","List the main points above as bullets."]
for part in ('first','back'):
    for i,(k,d) in enumerate((('code','32'),('prose','32'),('code','64'),('prose','64'))):
        p=open(f'{D}/{k}_{d}.txt').read(); p=(f'Document {i+1}, round {r}.\n' + p) + f'\n\n### Question\n{Q[(i+r+(part=="back"))%4]}\n\n### Answer\n'
        t0=time.time(); x=json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion',json.dumps(dict(prompt=p,n_predict=64,temperature=0,cache_prompt=True,ignore_eos=True)).encode(),{'Content-Type':'application/json'}),timeout=1800)); w=1000*(time.time()-t0); t=x['timings']
        res.append(dict(part=part,k=k,d=d,wall=w,t=t,c=x['content'])); json.dump(res,open(out,'w'))
        print(f"{n} {part} {k}{d} wait ms {w-t['predicted_ms']:.0f} prompt_ms {t['prompt_ms']:.0f} prompt_n {t['prompt_n']} cache_n {t.get('cache_n')}",flush=True)
