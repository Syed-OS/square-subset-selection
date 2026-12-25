import numpy as np
from core import *
d=60
rng=np.random.default_rng(1)
for z in [0.3,0.4,0.5,0.6]:
  for eps in [0,0.2,0.4,0.5,0.6,0.7]:
    Z=(rng.random((d,d))<z).astype(float)
    B=1-(1-eps)*Z
    S=np.sum(B**2)/d**2; mN=minN(B)/d**2
    ws={k:weighted_avg(B,np.abs(B)**k)/d**2 for k in [2,4,8]}
    thr=weighted_avg(B,(np.abs(B)>0.9).astype(float))/d**2
    print(f"z={z} eps={eps} S={S:.3f} minN={mN:.3f} obj={min(S,mN):.3f} w2={ws[2]:.3f} w4={ws[4]:.3f} w8={ws[8]:.3f} thr={thr:.3f} feas={feasible(B)}")
