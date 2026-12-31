# ckcli.py PORT OUT ROUND: wait before the first token, per text (code and prose, 32k and 64k): first prompt, 4 other questions, 3 turns that continue the talk, 1 long question (about 900 tokens)
import json,sys,urllib.request,statistics as S
port,out,r=sys.argv[1],sys.argv[2],int(sys.argv[3]); D='/home/llm/p100-opt/g2prompts'; res=[]
Q=["Summarize the text above.","List the main points above as bullets.","What is the most important part above, and why?","Give ten questions that the text above answers.","Describe three possible improvements to the text above.","Explain what a mutex is, with an example in C++.","Write a letter to a friend about what you read above.","Quote three interesting sentences from the text above and comment on them.","Continue the text above in the same style."]
def ask(p,n,kind,d,k):
    q=dict(prompt=p,n_predict=n,temperature=0,cache_prompt=True,ignore_eos=True)
    x=json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion',json.dumps(q).encode(),{'Content-Type':'application/json'}),timeout=1800))
    res.append(dict(kind=kind,d=d,k=k,t=x['timings'],c=x['content'])); json.dump(res,open(out,'w')); return x['content']
for d in ('32','64'):
    for k in ('code','prose'):
        text=open(f'{D}/{k}_{d}.txt').read(); q=lambda i:f'\n\n### Question\n{Q[(i+3*r)%9]}\n\n### Answer\n'
        ask(text+q(0),64,'first',d,k)
        for i in range(1,5): p=text+q(i); c=ask(p,64,'other',d,k)
        for i in range(5,8): p+=c+q(i); c=ask(p,64,'chat',d,k)
        long=' '.join(open(f'{D}/prose_0.txt').read().split()*8)[:4200]; ask(f'{text}\n\n### Question\nCompare the text above with this one: {long}\n\n### Answer\n',64,'long',d,k)
n=out.split('/')[-1][:-5]
for d in ('32','64'):
    for k in ('first','other','chat','long'):
        v=[x['t'] for x in res if x['d']==d and x['kind']==k]; print(f"{n} {k}{d} n{len(v)} prompt_n median {S.median(t['prompt_n'] for t in v):.0f} max {max(t['prompt_n'] for t in v)} wait ms median {S.median(t['prompt_ms'] for t in v):.0f} mean {S.mean(t['prompt_ms'] for t in v):.0f}",flush=True)
