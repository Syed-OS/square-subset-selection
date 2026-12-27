import sys, itertools, numpy as np
from scipy.optimize import linprog
s=float(sys.argv[1]); t=float(sys.argv[2]); cs=len(sys.argv)>3
base=[0,0.1,0.2,0.3,0.4,0.5,0.6,1/np.sqrt(2),0.75,0.8,0.85,0.9,0.95,0.98,1.0]
pos=np.array(sorted(set(np.round(base,12)))); vals=np.unique(np.concatenate([pos,-pos]))
Q=np.array(list(itertools.product(vals,repeat=4))); mu=Q[:,0]*Q[:,3]-Q[:,1]*Q[:,2]
k=np.abs(mu)<=1+1e-12; Q=Q[k]; mu=mu[k]; a,b,c,d=Q.T
nz=[v for v in pos if v>1e-12]
H=[]
for v in nz:
    row=np.zeros(len(Q))
    for x in (a,b,c,d): row+=(np.abs(np.abs(x)-v)<1e-12)*(mu**2-t*v*v)
    H.append(row)
H=np.array(H); Sig=(a**2+b**2+c**2+d**2)/4
E=np.array([(a**2*b**2+c**2*d**2)/2-s*s,(a**2*c**2+b**2*d**2)/2-s*s]) if cs else np.zeros((0,len(Q)))
ny=len(nz); ne=len(E)
A_ub=np.hstack([H.T,E.T,np.ones((len(Q),1)),Sig[:,None]])
A_eq=np.zeros((1,ny+ne+2)); A_eq[0,ny+ne]=1; A_eq[0,ny+ne+1]=s
res=linprog(np.concatenate([np.ones(ny+ne),[0,0]]),A_ub=A_ub,b_ub=np.zeros(len(Q)),A_eq=A_eq,b_eq=[1],
            bounds=[(0,None)]*(ny+ne)+[(None,None)]*2,method='highs')
print(len(Q),res.status)
if res.status==0:
    y=res.x[:ny]; z=res.x[ny:ny+ne]; kappa,lam=res.x[ny+ne:]
    sc=1/max(y)
    print("kappa",kappa*sc,"lam",lam*sc,"z",z*sc)
    for v,yy in zip(nz,y): print(f"  |v|={v:.4f} y={yy*sc:.5f}")
