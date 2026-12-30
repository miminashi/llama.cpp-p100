import re,sys,glob,os,collections
ansi=re.compile(r'\x1b\[[0-9;]*m')
def parse(f):
    c=collections.Counter(); s=ansi.sub('',open(f,errors='replace').read()); fails=[]
    for l in s.splitlines():
        m=re.match(r'^  ([A-Z][A-Za-z0-9_]*)\((.*)\): (.*)$',l)
        if m:
            r=m[3]
            if re.search(r'\bOK$',r): c['ok']+=1
            elif re.search(r'FAIL$',r): c['fail']+=1; fails.append(l[:200])
            elif 'not supported' in r: c['unsup']+=1
            else: c['other']+=1; fails.append('OTHER '+l[:200])
    m=re.search(r'(\d+)/(\d+) tests passed',s); c['P'],c['Q']=(int(m[1]),int(m[2])) if m else (-1,-1)
    c['nocase']=len(re.findall('no test case',s)); c['abort']=len(re.findall(r'GGML_ASSERT|GGML_ABORT|core dumped|dumped core|Aborted',s)); c['lastline']=0
    rc=f[:-4]+'.rc'; c['rc']=int(open(rc).read()) if os.path.exists(rc) else -99
    return c,fails,s
if __name__=='__main__':
    for d in sys.argv[1:]:
        t=collections.Counter(); print('=====',d); zero=[];bad=[];mism=[]
        fs=sorted(glob.glob(d))
        for f in fs:
            c,fl,s=parse(f); n=os.path.basename(f)[:-4]
            for k in('ok','fail','unsup','other'): t[k]+=c[k]
            t['P']+=max(c['P'],0); t['Q']+=max(c['Q'],0)
            if c['ok']!=c['P'] or c['ok']+c['fail']!=c['Q']: mism.append((n,dict(c)))
            if c['Q']==0 or (c['Q']==-1): zero.append((n,'rc',c['rc'],'unsup',c['unsup'],'summary',(c['P'],c['Q']),'nocase',c['nocase'],'abort',c['abort']))
            if c['rc'] or c['fail'] or c['abort']: bad.append((n,'rc',c['rc'],'ok',c['ok'],'fail',c['fail'],'unsup',c['unsup'],'other',c['other'],'abort',c['abort'],fl[:3]))
        print('files',len(fs),dict(t)); print('summary mismatch',mism); print('zero run / no summary:'); [print('  ',z) for z in zero]; print('rc/fail/abort:'); [print('  ',z) for z in bad]
