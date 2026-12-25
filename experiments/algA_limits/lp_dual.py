"""Farkas certificate for the PIV-only (and PIV+CS) relaxation."""
import sys, numpy as np
from scipy.optimize import linprog
from lp_relax import build_grid
h=float(sys.argv[1]); s=float(sys.argv[2]); t=float(sys.argv[3]); cs = len(sys.argv)>4
vals,Q,mu=build_grid(h)
a,b,c,d=Q.T
nz=[v for v in vals if abs(v)>1e-12]
H=[]
for v in nz:
    row=np.zeros(len(Q))
    for x in (a,b,c,d): row+=(np.abs(x-v)<1e-12)*(mu**2-t*v*v)
    H.append(row)
H=np.array(H)                       # need H pi >= 0
Sig=(a**2+b**2+c**2+d**2)/4
extra=[]
if cs:
    extra=[(a**2*b**2+c**2*d**2)/2 - s*s, (a**2*c**2+b**2*d**2)/2 - s*s]   # >= 0
E=np.array(extra) if extra else np.zeros((0,len(Q)))
# variables: y (len nz) >=0, z (len extra)>=0, kappa, lam free
ny=len(nz); ne=len(E)
# constraint: kappa + lam*Sig + y^T H + z^T E <= 0  for each q
A_ub=np.hstack([H.T, E.T, np.ones((len(Q),1)), Sig[:,None]])
b_ub=np.zeros(len(Q))
A_eq=np.zeros((1,ny+ne+2)); A_eq[0,ny+ne]=1; A_eq[0,ny+ne+1]=s
res=linprog(np.concatenate([np.ones(ny+ne),[0,0]]),A_ub=A_ub,b_ub=b_ub,A_eq=A_eq,b_eq=[1],
            bounds=[(0,None)]*(ny+ne)+[(None,None)]*2,method='highs')
print(res.status,res.message)
if res.status==0:
    y=res.x[:ny]; z=res.x[ny:ny+ne]; kappa,lam=res.x[ny+ne:]
    print("kappa",kappa,"lam",lam,"z",z)
    for v,yy in zip(nz,y):
        if yy>1e-9: print(f"  v={v:+.4f} y={yy:.5f} y/v^2={yy/v/v:.5f}")
