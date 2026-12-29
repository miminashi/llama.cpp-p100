import struct,sys,os
# minimal GGUF header reader: host-side big tensors with offsets
f=open(sys.argv[1],'rb'); r=lambda k:struct.unpack('<'+k,f.read(struct.calcsize('<'+k)))[0]
f.read(4); r('I'); nt=r('Q'); nk=r('Q'); S=lambda:f.read(r('Q')).decode('utf8','replace')
sz={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
def val(t):
    if t==8: return S()
    if t==9:
        e=r('I'); n=r('Q')
        if e==8:
            for _ in range(n): f.seek(r('Q'),1)
        else: f.seek(sz[e]*n,1)
        return None
    return f.read(sz[t])
al=32
for _ in range(nk):
    k=S(); v=val(r('I'))
    if k=='general.alignment': al=struct.unpack('<I',v)[0]
T=[]
for _ in range(nt):
    n=S(); d=[r('Q') for _ in range(r('I'))]; ty=r('I'); T.append((r('Q'),n,d,ty))
b=(f.tell()+al-1)//al*al; T.sort(); end=os.path.getsize(sys.argv[1])-b
for i,(o,n,d,ty) in enumerate(T):
    s=(T[i+1][0] if i+1<len(T) else end)-o
    if 'embd' in n or s>1e9: print(n,d,'type',ty,'offset',b+o,'size %.2f GiB'%(s/2**30))
