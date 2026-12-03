# -*- coding: utf-8 -*-
"""s18 校准与跨天气 AUROC 可视化（供论文 3.5 节校准证据）。

读 s16_calibration.py 产出的两个 csv：
  - 05_results/calibration_summary.csv         （同域 AUROC + ECE）
  - 05_results/calibration_cross_weather.csv   （O1 浓雾→雪/雨/轻雾 跨天气 AUROC）

输出（05_results/figures/，300 dpi）：
  fig6_auroc_cross_weather.png   跨天气 AUROC 柱状图（副头跨分布证据）
  fig7_calibration.png           ECE 可靠性图（各配置 reliability diagram）

用法：python s18_plot_calibration.py（需先跑完 s16）
"""
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RES = os.path.join(ROOT, "05_results")
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_csv(path):
    if not os.path.exists(path):
        return None
    return list(csv.DictReader(open(path, encoding="utf-8-sig")))


def fig6_cross_weather_auroc():
    """跨天气 AUROC 柱状图：O1（浓雾训练）在雪/雨/轻雾测试帧的误分检测 AUROC。"""
    rows = load_csv(os.path.join(RES, "calibration_cross_weather.csv"))
    if not rows:
        print("无 calibration_cross_weather.csv，先跑 s16"); return
    weathers = [r["test_weather"] for r in rows]
    aucs = [float(r["auroc"]) for r in rows]
    los = [float(r["auroc"]) - float(r["auroc_ci_lo"]) for r in rows]
    his = [float(r["auroc_ci_hi"]) - float(r["auroc"]) for r in rows]

    plt.figure(figsize=(5, 3.5), dpi=300)
    x = np.arange(len(weathers))
    bars = plt.bar(x, aucs, 0.5, yerr=[los, his], capsize=4, color="#d95f02")
    plt.axhline(0.5, color="gray", ls="--", lw=1, label="随机（0.5）")
    plt.axhline(0.65, color="green", ls=":", lw=1, label="跨分布阈值（0.65）")
    for xi, v in zip(x, aucs):
        plt.text(xi, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    plt.xticks(x, ["浓雾→雪", "浓雾→雨", "浓雾→轻雾"])
    plt.ylim(0.4, 1.0)
    plt.ylabel("误分检测 AUROC")
    plt.title("不确定性头跨天气误分检测（O1 浓雾训练）")
    plt.legend(fontsize=7)
    plt.tight_layout()
    out = os.path.join(FIG, "fig6_auroc_cross_weather.png")
    plt.savefig(out); plt.close()
    print(f"{out} ✓")


def fig7_calibration():
    """ECE 可靠性图（各配置），画在同一个图里对比。"""
    rows = load_csv(os.path.join(RES, "calibration_summary.csv"))
    if not rows:
        print("无 calibration_summary.csv，先跑 s16"); return
    # 只画有 ECE 数值的配置
    exps = [r["exp_id"] for r in rows if r.get("ece")]
    eces = [float(r["ece"]) for r in rows if r.get("ece")]
    if not exps:
        print("无 ECE 数据"); return

    plt.figure(figsize=(6, 3.5), dpi=300)
    x = np.arange(len(exps))
    bars = plt.bar(x, eces, 0.5, color="steelblue")
    for xi, v in zip(x, eces):
        plt.text(xi, v + 0.002, f"{v:.3f}", ha="center", fontsize=8)
    plt.xticks(x, exps, fontsize=8)
    plt.ylabel("ECE（10 bins，越低越校准）")
    plt.title("期望校准误差（ECE）")
    plt.tight_layout()
    out = os.path.join(FIG, "fig7_calibration.png")
    plt.savefig(out); plt.close()
    print(f"{out} ✓")


if __name__ == "__main__":
    fig6_cross_weather_auroc()
    fig7_calibration()
    print("s18 完成。")
