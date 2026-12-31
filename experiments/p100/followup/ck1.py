# ck1.py PORT OUT: 32k text, first prompt, then 2 other questions and 3 turns that continue the talk, for a server log with time stamps
import json,sys,urllib.request
port,out=sys.argv[1:3]; text=open('/home/llm/p100-opt/g2prompts/prose_32.txt').read(); res=[]
def ask(p,n):
    q=dict(prompt=p,n_predict=n,temperature=0,cache_prompt=True,ignore_eos=True)
    x=json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion',json.dumps(q).encode(),{'Content-Type':'application/json'}),timeout=1800)); t=x['timings']; res.append(dict(t=t,c=x['content'])); json.dump(res,open(out,'w')); print(out.split('/')[-1],t['cache_n'],t['prompt_n'],round(t['prompt_ms']),flush=True); return x['content']
q=lambda s:f'\n\n### Question\n{s}\n\n### Answer\n'
ask(text+q('Summarize the text above.'),32)
for s in ('List the main points above as bullets.','Give ten questions that the text above answers.'): p=text+q(s); c=ask(p,32)
for s in ('Say more about the first one.','And the second?','Thanks. What did you leave out?'): p+=c+q(s); c=ask(p,32)
