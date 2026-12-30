# first.py PORT OUT ARG: prompt time of the first three requests after the start
import json,sys,urllib.request
port,out=sys.argv[1:3]; t=open('/home/llm/p100-opt/g2prompts/code_32.txt').read(); r=[]
for i in range(3):
    q=dict(prompt=t[i*3000:i*3000+3000],n_predict=32,temperature=0,cache_prompt=False,ignore_eos=True)
    r.append(json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion',json.dumps(q).encode(),{'Content-Type':'application/json'}),timeout=600)))
json.dump(r,open(out,'w')); print(out.split('/')[-1][:-5],'prompt ms',[round(x['timings']['prompt_ms']) for x in r],'tokens',[x['timings']['prompt_n'] for x in r],'text',__import__('hashlib').md5(''.join(x['content'] for x in r).encode()).hexdigest()[:8])
