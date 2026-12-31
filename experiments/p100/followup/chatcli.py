# chatcli.py PORT OUT ROUND [short|full]: /v1/chat/completions with the chat template, temperature 0.7, fixed seeds, the model's own stop
# talks: 3 without context (2 turns), and per 32k text (code, prose) 1 talk of 3 turns. Prints wait before the first token, generation speed, acceptance
import json,sys,time,urllib.request,statistics as S
port,out,r=sys.argv[1],sys.argv[2],int(sys.argv[3]); full=(sys.argv[4:] or ['full'])[0]=='full'; D='/home/llm/p100-opt/g2prompts'; res=[]; NMAX=2560 if full else 768
A=[("Explain how a hash table handles collisions, with a short C example.","Now show the same with open addressing."),("Plan a three day trip to Kyoto in autumn.","Make it cheaper, and add one museum."),
("Write a Python function that merges overlapping intervals, with tests.","What is its time complexity, and can it be better?"),("日本の四季について、短いエッセイを書いてください。","もう少しくだけた文体に直してください。"),
("What are the trade-offs between TCP and QUIC?","Which one would you pick for a chat app, and why?"),("Write a short story about a lighthouse keeper.","Rewrite the ending so that it is happy."),
("Bashで、7日より古いログを圧縮するスクリプトを書いてください。","エラー処理を足してください。"),("Explain Bayes' theorem with a medical test example.","Do the same with a spam filter."),
("Compare SQLite and PostgreSQL for a small web app.","Write the schema for users and posts in SQLite."),("Describe how a CPU branch predictor works.","How does that relate to Spectre?"),
("Rustの所有権を初心者向けに説明してください。","借用の例を3つ挙げてください。"),("Give me a weekly workout plan without equipment.","I have a bad knee. Adjust the plan.")]
F=["Summarize this text in five bullets.","What is the weakest part of it, and why?","Suggest a concrete improvement for that part.","Write a short note to a colleague about all of this."]
def turn(kind,msgs,seed,n):
    q=dict(messages=msgs,temperature=0.7,seed=seed,max_tokens=n,cache_prompt=True,stream=False); t0=time.time()
    x=json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',json.dumps(q).encode(),{'Content-Type':'application/json'}),timeout=1800))
    m=x['choices'][0]['message']; t=x['timings']; res.append(dict(kind=kind,t=t,wall=time.time()-t0,content=m.get('content'),think=m.get('reasoning_content'))); json.dump(res,open(out,'w'),ensure_ascii=False)
    msgs.append(dict(role='assistant',content=m.get('content') or ''))
for i in range(3 if full else 2):
    a=A[(i+3*r)%12]; ms=[]
    for k,q in enumerate(a): ms.append(dict(role='user',content=q)); turn('short',ms,100*r+10*i+k,NMAX)
for j,k in enumerate(('code','prose') if full else ('code',)):
    ms=[dict(role='user',content=open(f'{D}/{k}_32.txt').read()+'\n\n'+F[0])]
    for i in range(3 if full else 2):
        if i: ms.append(dict(role='user',content=F[i]))
        turn('doc-first' if i==0 else 'doc-next',ms,1000+100*r+10*j+i,NMAX)
n=out.split('/')[-1][:-5]
for kind in ('short','doc-first','doc-next'):
    v=[x['t'] for x in res if x['kind']==kind]; s=lambda f:sum(x.get(f,0) for x in v)
    print(f"{n} {kind} n{len(v)} wait ms median {S.median(x['prompt_ms'] for x in v):.0f} prompt_n median {S.median(x['prompt_n'] for x in v):.0f} gen {1000*s('predicted_n')/s('predicted_ms'):.2f} t/s tokens {s('predicted_n')} acc {s('draft_n_accepted')/max(s('draft_n'),1):.3f} cut {sum(x['predicted_n']>=NMAX for x in v)} no text {sum(not x['content'] for x in res if x['kind']==kind)}",flush=True)
