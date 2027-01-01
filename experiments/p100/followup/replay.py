import json
r=json.load(open("results/w40/m27.json")); s=open("soak3.py").read()
pre=s.split("def ask(")[0].replace("sys.argv[1],sys.argv[2],float(sys.argv[3]),int(sys.argv[4])","0,0,30,200000")
body=s.split("\nn=0\n")[1]
g={}; exec(pre,g); g.update(rec=r,n=0,bad=[])
loop=body.split("    k=R.choice(names)")[0].replace("while time.time()-t0<mins*60:","while n<len(rec):")+'''    k=R.choice(names); q=f'\\n\\n### Question\\nWhat is the secret code {k}? Reply with the number only.\\n\\n### Answer\\n'; base=d['text']+''.join(d['turns'])+q
    x=rec[n]; assert x['doc']==d['id'] and x['act']==act,(n,x['doc'],d['id'],act); ok=d['codes'][k] in x['c']; assert ok==x['ok']
    if not ok:
        m=f'The secret code {k} is'; p=base.find(m); print(n,'doc',d['id'],act,k,d['codes'],'count',base.count(m),'pos %.2f'%(p/len(d['text'])),repr(base[max(0,p-25):p+45]),'->',repr(x['c'][:170])); bad.append(dict(p=base,code=d['codes'][k],n=n))
    d['turns'].append(q+d['codes'][k]+'\\n'); n+=1
'''
exec(loop,g); json.dump(g["bad"],open("results/w40/bad27.json","w")); print(len(g["bad"]))
