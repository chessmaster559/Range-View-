# -*- coding: utf-8 -*-
"""s09 去噪—分割相关性分析（Spearman ρ）。对应操作流程 3.9 节。

读取：05_results/eval_summary.csv（各实验的去噪 F1 与 mIoU，浓雾测试行）
输出：控制台打印 Spearman ρ 与 p 值；05_results/figures/fig_corr.png
判读：ρ≥0.5 且 p<0.05 → 去噪收益真实；否则如实写"相关性不显著"。
"""
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
EVAL = os.path.join(ROOT, "05_results", "eval_summary.csv")
FIG = os.path.join(ROOT, "05_results", "figures")
os.makedirs(FIG, exist_ok=True)


def main():
    # 2026-11-23 修复：B1 无去噪头（F1 为空），不能先按 F1 非空过滤再找 B1。
    # 改为两条线：全部浓雾行取 B1 均值作基线；仅有 F1 的行（B3/A7）进相关性分析。
    all_fog = []      # (exp_id, seed, mIoU) 全部浓雾行
    f1_pts = []       # (exp_id, F1, mIoU) 有去噪 F1 的行
    with open(EVAL, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["test_weather"] != "dense_fog":
                continue
            all_fog.append((r["exp_id"], int(r["seed"]), float(r["mIoU"])))
            if r["noise_F1"] not in ("", "—"):
                f1_pts.append((r["exp_id"], float(r["noise_F1"]), float(r["mIoU"])))
    b1 = [m for e, s, m in all_fog if e == "B1"]
    if not b1:
        print("缺少 B1 浓雾结果，先跑 B1 再执行本脚本")
        return
    base = float(np.mean(b1))
    pts = [(e, f1, m - base) for e, f1, m in f1_pts]
    f1s = np.array([p[1] for p in pts])
    dm = np.array([p[2] for p in pts])
    print(f"基线 B1 浓雾 mIoU = {base:.4f}；带去噪 F1 的点：{sorted(set(p[0] for p in pts))}")

    rho, p = spearmanr(f1s, dm)
    if np.isnan(rho):
        print(f"n={len(pts)}  Spearman ρ 无法计算（存在并列全同序列）")
        rho, p = 0.0, 1.0
    else:
        print(f"n={len(pts)}  Spearman ρ = {rho:.3f}  p = {p:.4f}")
    print("注：No-Go 降级后仅 B3/A7 两个配置带去噪 F1（n=6，统计功效有限），判读按预注册阈值如实执行。")
    if rho >= 0.5 and p < 0.05:
        print("判读：去噪 F1 与 ΔmIoU 显著正相关 → 去噪收益真实（填「10 相关性分析」）")
    else:
        print("判读：相关性不显著 → 论文如实写'相关性不显著'并讨论边界条件")

    plt.figure(figsize=(5, 4), dpi=300)
    plt.scatter(f1s, dm, c="steelblue")
    for e, f1, d in pts:
        plt.annotate(e, (f1, d), fontsize=6, alpha=0.7)
    plt.axhline(0, color="gray", lw=0.5)
    plt.xlabel("Denoise F1")
    plt.ylabel("ΔmIoU (vs B1)")
    plt.title(f"Spearman ρ={rho:.3f} (p={p:.3f})")
    plt.tight_layout()
    out = os.path.join(FIG, "fig_corr.png")
    plt.savefig(out)
    print(f"图已保存 → {out}")


if __name__ == "__main__":
    main()
