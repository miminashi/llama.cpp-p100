# usage: g2cli.py PORT OUT ROUND PARTS ; PARTS: comma list of pp32,pp64,g0,g32,g64,pp120. ROUND 0-2 picks 16 of the 48 questions, "1q4" = round 1, only 4 per text
import json,sys,time,urllib.request
Q=["Summarize the text above.","List the main points above as bullets.","Write a short review of the text above.","What is the most important part above, and why?",
"Write a C function that parses a comma-separated list of integers.","Explain step by step how a hash table works.","Write a Python script that counts words in a file.",
"Describe three possible improvements to the text above.","Write a letter to a friend about what you read above.","Give ten questions that the text above answers.",
"Write unit tests for a stack class in Python.","Explain the difference between TCP and UDP.","Continue the text above in the same style.","Write a bash script that backs up a directory.",
"Explain what a mutex is, with an example in C++.","Tell the history of the bicycle.","Make a table that compares the topics above.","Write an SQL schema for a small library, with comments.",
"Explain why the sky is blue to a child.","Write a JavaScript function that debounces another function.","Describe how bread is made.","Quote three interesting sentences from the text above and comment on them.",
"Write a regular expression for email addresses and explain it.","Give advice for learning a new language."]
port,out,rnd,parts=sys.argv[1:5]; parts=parts.split(','); rnd,_,lim=rnd.partition('q'); rnd=int(rnd); lim=int(lim or 8)
D='/home/llm/p100-opt/g2prompts'; res=[]
def ask(p,n,cache=True):
    q=dict(prompt=p,n_predict=n,temperature=0,cache_prompt=cache,ignore_eos=True)
    r=json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion',json.dumps(q).encode(),{'Content-Type':'application/json'}),timeout=1800))
    return r['timings'],r['content']
name=out.split('/')[-1][:-5]
def save(): json.dump(res,open(out,'w'))
for d in ('0','32','64','120'):
    for k in ('code','prose'):
        if d=='120' and k=='prose': continue
        if not {f'pp{d}',f'g{d}'}&set(parts): continue
        text=open(f'{D}/{k}_{d}.txt').read()
        if f'pp{d}' in parts:
            t,c=ask(text,64 if d=='120' else 1,False); res.append(dict(part='pp',d=d,k=k,t=t,c=c)); save()
            print(f"{name} pp{d} {k} n {t['prompt_n']} {t['prompt_per_second']:.1f} t/s"+(f" gen {t['predicted_per_second']:.1f} {c[:80]!r}" if d=='120' else ''),flush=True)
        if f'g{d}' in parts:
            for i in [i for i in range(24) if i%3==rnd][:lim]:
                t,c=ask(f'{text}\n\n### Question\n{Q[i]}\n\n### Answer\n',384); res.append(dict(part='g',d=d,k=k,i=i,t=t,c=c)); save()
for d in ('0','32','64'):
    v=[x['t'] for x in res if x['part']=='g' and x['d']==d]
    if not v: continue
    s=lambda f:sum(x.get(f,0) for x in v); ms=s('predicted_ms'); cyc=s('predicted_n')-s('draft_n_accepted')
    pc=[x['predicted_ms']/(x['predicted_n']-x.get('draft_n_accepted',0)) for x in v]
    print(f"{name} g{d} q{len(v)} {1000*s('predicted_n')/ms:.2f} t/s acc {s('draft_n_accepted')/max(s('draft_n'),1):.4f} ms/cycle {ms/cyc:.2f} [{min(pc):.1f}-{max(pc):.1f}]{' ** UNSTABLE **' if max(pc)>1.15*min(pc) else ''} prompt_n max {max(x['prompt_n'] for x in v)} sum {s('prompt_n')} prompt_ms {s('prompt_ms'):.0f}",flush=True)
