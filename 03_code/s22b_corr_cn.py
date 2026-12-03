# -*- coding: utf-8 -*-
"""生成中文版相关性散点图（数据与 s09 一致，标签中文化）。
输出 05_results/figures/fig_corr_cn.png，供中文稿使用。
"""
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RES = os.path.join(ROOT, "05_results")
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

rows = list(csv.DictReader(open(os.path.join(RES,"eval_summary.csv"), encoding="utf-8-sig")))
f1_pts, b1 = [], []
for r in rows:
    if r["test_weather"] != "dense_fog":
        continue
    if r["exp_id"] == "B1":
        b1.append(float(r["mIoU"]))
    if r["noise_F1"] not in ("", "-", "—"):
        f1_pts.append((r["exp_id"], float(r["noise_F1"]), float(r["mIoU"])))
base = float(np.mean(b1))
pts = [(e, f1, m - base) for e, f1, m in f1_pts]
f1s = np.array([p[1] for p in pts]); dm = np.array([p[2] for p in pts])
rho, p = spearmanr(f1s, dm)

fig, ax = plt.subplots(figsize=(5, 4), dpi=600)
ax.scatter(f1s, dm, c="steelblue")
for e, f1, d in pts:
    ax.annotate(e, (f1, d), fontsize=6, alpha=0.7)
ax.axhline(0, color="gray", lw=0.5)
ax.set_xlabel("去噪 F1")
ax.set_ylabel("mIoU 提升（相对 B1）")
ax.set_title("Spearman ρ=%.3f（p=%.3f）" % (rho, p))
plt.tight_layout()
out = os.path.join(RES, "figures", "fig_corr_cn.png")
fig.savefig(out, dpi=600, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("中文相关性图 ->", out, "ρ=%.3f p=%.3f" % (rho, p))
