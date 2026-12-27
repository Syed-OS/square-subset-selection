"""Dual certificate search: find w(|v|)>=0, z1,z2>=0, beta, C with
   G(q) = sum_c w(|x_c|)(mu^2 - t x_c^2) + z1 (a2b2+c2d2)/2 + z2 (a2c2+b2d2)/2 + beta*Sigma <= C on grid,
minimizing phi(s0) = C - (z1+z2) s0^2 - 4 beta s0, normalisation sum_v w(v) = 1 (w on positive grid).

Usage: python dual_certificate34.py s0 t [h]   (grid step h, default 0.05).
With no arguments it runs the two cases stored in dual_certificate34.log:
(s0, t, h) = (0.75, 0.76, 0.1) and (0.75, 0.755, 0.05)."""
import sys, itertools, numpy as np
from scipy.optimize import linprog

def grid(pos):
    pos=np.array(sorted(set(np.round(pos,12))))
    vals=np.unique(np.concatenate([pos,-pos]))
    Q=np.array(list(itertools.product(vals,repeat=4)))
    mu=Q[:,0]*Q[:,3]-Q[:,1]*Q[:,2]
    k=np.abs(mu)<=1+1e-12
    return pos,Q[k],mu[k]

def solve(pos,Q,mu,s0,t,cs=True,sym=True):
    a,b,c,d=Q.T
    nz=[v for v in pos if v>1e-12]
    n=len(Q)
    cols=[]
    for v in nz:
        col=np.zeros(n)
        for x in (a,b,c,d): col+=(np.abs(np.abs(x)-v)<1e-12)*(mu**2-t*v*v)
        cols.append(col)
    H=np.array(cols).T  # n x nv
    R=(a**2*b**2+c**2*d**2)/2; Cc=(a**2*c**2+b**2*d**2)/2; Sig=a**2+b**2+c**2+d**2
    nv=len(nz)
    # vars: w (nv), z1, z2, beta, C
    if sym:
        Zcols=[(R+Cc)[:,None]]
    else:
        Zcols=[R[:,None],Cc[:,None]]
    nzv=len(Zcols)
    A_ub=np.hstack([H]+Zcols+[Sig[:,None],-np.ones((n,1))])
    b_ub=np.zeros(n)
    cost=np.zeros(nv+nzv+2)
    cost[nv:nv+nzv]=-s0*s0*(2 if sym else 1); cost[nv+nzv]=-4*s0; cost[-1]=1
    A_eq=np.zeros((1,nv+nzv+2)); A_eq[0,:nv]=1
    bounds=[(0,None)]*nv+[(0,None) if cs else (0,0)]*nzv+[(None,None)]*2
    res=linprog(cost,A_ub=A_ub,b_ub=b_ub,A_eq=A_eq,b_eq=[1],bounds=bounds,method='highs')
    return res,nz,nzv

def run(s0,t,h):
    pos=list(np.arange(0,1+1e-9,h))+[1/np.sqrt(2)]
    pos,Q,mu=grid(pos)
    res,nz,nzv=solve(pos,Q,mu,s0,t)
    print(len(Q),res.status,"phi=",res.fun)
    x=res.x; nv=len(nz)
    print("z",x[nv:nv+nzv],"beta",x[nv+nzv],"C",x[-1])
    for v,ww in zip(nz,x[:nv]):
        if ww>1e-9: print(f"  v={v:.4f} w={ww:.5f}")

if __name__=="__main__":
    if len(sys.argv)>2:
        run(float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]) if len(sys.argv)>3 else 0.05)
    else:
        for args in ((0.75,0.76,0.1),(0.75,0.755,0.05)):
            run(*args)
