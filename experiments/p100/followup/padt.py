import json,sys,urllib.request
port,out,r=sys.argv[1:4]; res=[]
for i,p in enumerate(["Write a C function that reverses a linked list, then explain it.","Explain how a hash table handles collisions.","Write a short story about a lighthouse keeper."]):
    x=json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}/completion',json.dumps(dict(prompt=p,n_predict=256,temperature=0,cache_prompt=True,ignore_eos=True)).encode(),{'Content-Type':'application/json'}),timeout=600))
    t=x['timings']; res.append(x['content']); print(f"q{i} {t['predicted_per_second']:.1f} t/s drafted {t.get('draft_n')} accepted {t.get('draft_n_accepted')}",flush=True)
json.dump(res,open(out,'w'))
