import sys, numpy as np
from lp_relax import build_grid, tstar
h=float(sys.argv[1]); use=tuple(sys.argv[2].split(','))
svals=[float(x) for x in sys.argv[3].split(',')]
vals,Q,mu=build_grid(h)
print("grid",len(vals),"points",len(Q),"use",use,flush=True)
for s in svals:
    t=tstar(Q,mu,vals,s,use,it=22)
    print(f"s={s:.3f} t*={t:.4f} 3(1-s)={3*(1-s):.4f} min={min(s,t):.4f}",flush=True)
