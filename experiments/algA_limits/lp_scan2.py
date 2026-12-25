import sys, itertools, numpy as np
from lp_relax import tstar
use=tuple(sys.argv[1].split(','))
svals=[float(x) for x in sys.argv[2].split(',')]
base=[0,0.25,0.5,1/np.sqrt(2),0.8,0.85,0.9,0.95,0.98,1.0]
pos=np.array(sorted(set(np.round(base,12))))
vals=np.unique(np.concatenate([pos,-pos]))
Q=np.array(list(itertools.product(vals,repeat=4)))
mu=Q[:,0]*Q[:,3]-Q[:,1]*Q[:,2]
keep=np.abs(mu)<=1+1e-12
Q=Q[keep]; mu=mu[keep]
print("grid",len(vals),"points",len(Q),flush=True)
for s in svals:
    t=tstar(Q,mu,vals,s,use,it=20)
    print(f"s={s:.3f} t*={t:.4f} 3(1-s)/s={3*(1-s)/s:.4f} 3(1-s)={3*(1-s):.4f}",flush=True)
