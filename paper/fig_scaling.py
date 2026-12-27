"""Figure SM1: B(U)/d^{3/2} for balanced frames (n = 2d)."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C1, C2 = "#257de0", "#f47230"   # validated categorical slots 1-2 (light)
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"

# certified lower bounds for B_d (exact certification, section 7.1)
ext = {2: 3 + 5 ** 0.5, 3: 9.159547, 4: 13.662682, 5: 20.0, 6: 24.605551, 7: 28.698357, 8: 34.786936, 9: 39.0}
rows = list(csv.DictReader(open("results/haar_scaling.csv")))
ds = sorted({int(r["d"]) for r in rows})
hm = [np.mean([float(r["local"]) for r in rows if int(r["d"]) == d]) / d ** 1.5 for d in ds]
hs = [np.std([float(r["local"]) for r in rows if int(r["d"]) == d]) / d ** 1.5 for d in ds]

plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT2})
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
d = sorted(ext); ax.plot(d, [ext[x] / x ** 1.5 for x in d], "-o", color=C1, lw=2, ms=6,
                         label=r"certified lower bound for $B_d$")
ax.errorbar(ds, hm, yerr=hs, fmt="-^", color=C2, lw=2, ms=6, capsize=2,
            label=r"Haar frames (local search)")
# independent samples of Table 3 (Algorithm 3.1 + local search; results/ablation_runtime.log)
t3d, t3v = [64, 128, 256], [0.682, 0.719, 0.767]
ax.plot(t3d, t3v, "--^", color=C2, lw=1.2, ms=6, mfc="white", mew=1.5,
        label=r"Haar frames, Table 3 samples")
ax.axhline(3 * 3 ** 0.5 / (8 * (2 * np.log(2)) ** 0.5), color=TXT2, lw=1, ls="--")  # 0.55165...
ax.text(280, 0.575, r"reported $\liminf\, B_d/d^{3/2}\geq0.5516$", color=TXT2, fontsize=8, ha="right")
ax.set_xscale("log"); ax.set_xlabel(r"$d$ ($n=2d$)"); ax.set_ylabel(r"$B(U)/d^{3/2}$")
ax.set_ylim(0.4, 2.0); ax.set_xticks([2, 5, 10, 25, 50, 100, 250]); ax.set_xticklabels(["2", "5", "10", "25", "50", "100", "250"])
for s in ("top", "right"): ax.spines[s].set_visible(False)
h, l = ax.get_legend_handles_labels(); o = [0, 2, 1]
ax.legend([h[i] for i in o], [l[i] for i in o], frameon=False, fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig("paper/fig_scaling.pdf"); fig.savefig("paper/fig_scaling.png", dpi=150)
