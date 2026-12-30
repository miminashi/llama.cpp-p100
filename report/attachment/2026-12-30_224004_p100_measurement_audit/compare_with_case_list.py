import re,glob,collections,subprocess
B='/tmp/claude-1000/s/953356803067/scratchpad/audit/'; exec(open(B+'cov.py').read().split("F=B+")[0]); F=B+'final/results/ops/'
C=[l.rstrip('\n').split('\t') for l in open(B+'enum/cases.txt')]
names=collections.Counter(subprocess.run(['c++filt','-t',c[0]],capture_output=True,text=True).stdout.strip() for c in C[:0])
want=[c[1] for c in C if c[0]=='12test_mul_mat']; W=set('MUL_MAT('+v+')' for v in want)
A=cases([F+'per14/MUL_MAT.log']); M=cases(glob.glob(F+'per14b/step14-MM-*.log')); R=set(A)|set(M)
print('all plain MUL_MAT cases',len(want),'unique',len(W),'| all-in-one',len(A),'| union run or judged',len(W&R),'| log lines not in list',len(R-W))
miss=W-R; ok=[k for k in W&R if (A.get(k) or M.get(k)).strip().startswith('OK')]
print('OK unique',len(ok),'not supported',len(W&R)-len(ok),'never reached',len(miss))
print(collections.Counter((re.search(r'type_a=(\w+)',k)[1],'k_v!=0' if 'k_v=0,' not in k else 'k_v=0') for k in miss))
print([k for k in miss if 'nvfp4' in k][:4]); print([k for k in miss if 'nvfp4' not in k][:4])
