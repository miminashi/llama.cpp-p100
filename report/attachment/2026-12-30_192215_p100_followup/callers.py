# callers.py <prof file> <ms per cycle>: which ggml/llama functions lead to a CUDA call
import sys,re,collections
src=open('profan.py').read().split("inc=collections")[0]; exec(src)
ms=float(sys.argv[2]); N=len(S)
for pat in ('cudaLaunchKernel','cudaGraphLaunch','cudaMemcpyAsync','cudaStreamSynchronize','cudaEvent','cudaGraph(?!Launch)'):
    c=collections.Counter(); tot=0
    for s in S:
        ns=[name(x) for x in s]
        i=[k for k,n in enumerate(ns) if re.search(pat,n)]
        if not i: continue
        tot+=1
        up=[re.sub(r' \[.*','',n) for n in ns[max(i)+1:] if re.search(r'libggml|libllama|cublas',n)][:4]
        c[' < '.join(up)]+=1
    print(f'== {pat} {tot/N*ms:.2f} ms')
    for k,v in c.most_common(9): print(f'  {v/N*ms:.2f}  {k[:230]}')
