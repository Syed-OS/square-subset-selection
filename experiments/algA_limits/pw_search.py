import sys, numpy as np
from pointwise import maximize
sigma=float(sys.argv[1]); t=float(sys.argv[2])
lo=3*(1-t)/(sigma-0.75); hi=4*t/(1-sigma)
print("lam interval",lo,hi)
for theta in [0.5,0.55,0.6,0.65,0.7,0.75]:
    for lam in np.linspace(lo,hi,4):
        val,q,pat=maximize(theta,t,lam,sigma,starts=15,seed=1)
        print(f"theta={theta} lam={lam:.3f} maxG={val:.4f} q={np.round(q,3)} pat={pat}",flush=True)
