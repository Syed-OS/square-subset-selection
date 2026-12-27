import numpy as np
from core import minN
rng = np.random.default_rng(12345)
z = 0.392
for d in [100, 200, 400, 800, 1600, 3200]:
    B = 1.0 - (rng.random((d, d)) < z)
    S = B.sum(); mn = minN(B)
    print(f"d={d}  S/d^2={S/d**2:.4f}  minN/d^2={mn/d**2:.4f}  min/d^2={min(S,mn)/d**2:.4f}  "
          f"excess/(2d)={(min(S,mn)-d*d/2)/(2*d):.2f}", flush=True)
zz = (10 - np.sqrt(28)) / 12
print("limit: z*=%.4f value=%.5f" % (zz, zz * (1 - zz) * (3 - 2 * zz)))
