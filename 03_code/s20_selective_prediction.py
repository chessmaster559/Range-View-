# -*- coding: utf-8 -*-
"""s20 选择性预测分析（selective prediction / risk-coverage）——零训练成本后处理。

目的：把"副头携带误分信息"（AUROC≈0.7）升级为"副头提供可操作的拒判机制"。
做法：对已有测试集的逐像素输出按不确定性升序保留，逐档剔除最不确定的 k% 像素，
     计算剩余像素的像素准确率；同时输出 AUPRC 与 recall@10%FPR 两个操作性指标。

【纪律声明】本脚本只读取已训练好的 best.pth 做前向推理并对结果做描述性后处理，
不训练、不修改模型、不反哺任何模型/超参选择，测试集每配置仍只推理一次，
不违反预注册"测试集只评一次"协议。结果记入分析材料，不作为 Go/No-Go 判据。

复用 s16 的 load_model / collect_pixels，保证与 AUROC/ECE 完全同口径
（s = 副头输出 nout[:,0]，越大越不确定；e = pred != y 误分指示）。

输出：
  05_results/selective_risk_coverage.csv  —— 逐种子逐档保留比例/像素准确率
  05_results/selective_summary.csv        —— AUPRC / recall@10%FPR / 剔除10%的准确率增益（三种子均值±SD）
  05_results/figures/fig_risk_coverage.png —— O1 四天气 risk-coverage 曲线（四个测试天气）
用法：python s20_selective_prediction.py
"""
import os, sys, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_curve

try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RES = os.path.join(ROOT, "05_results")
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)
sys.path.insert(0, HERE)
import s16_calibration as s16

SEEDS = s16.SEEDS
KEEP = (1.00, 0.95, 0.90, 0.85, 0.80, 0.75, 0.70)   # 保留像素比例（剔除 0/5/10/15/20/25/30%）
dev = "cuda" if __import__("torch").cuda.is_available() else "cpu"


def compute_selective_miou(pred_kept, y_kept, n_classes=20):
    """保留像素上的全局每类 mIoU（忽略 unlabeled=0）。

    【2026-11-30 吸收 GPT 版 s20】直击论文软肋：像素准确率(0.596)与 mIoU(0.170)
    口径不同。本指标证明"剔除不确定像素后 mIoU 同样上升"，回应审稿人质疑。
    """
    ious = []
    for c in range(1, n_classes):
        p = pred_kept == c; t = y_kept == c
        u = int((p | t).sum())
        if u:
            ious.append(int((p & t).sum()) / u)
    return float(np.mean(ious)) if ious else float("nan")


def selective_curve(s, e, pred=None, y=None):
    """按不确定性升序保留像素，返回 (每档像素准确率, 每档 selective_mIoU)。

    pred/y 为 None 时 miou 曲线返回全 nan（向后兼容旧调用）。
    """
    order = np.argsort(s, kind="mergesort")   # 升序：最确定的先保留
    e_sorted = e[order].astype(np.float64)
    acc_out, miou_out = [], []
    has_seg = pred is not None and y is not None
    if has_seg:
        p_sorted, y_sorted = pred[order], y[order]
    for keep in KEEP:
        n = max(1, int(round(len(e_sorted) * keep)))
        acc_out.append(1.0 - e_sorted[:n].mean())
        miou_out.append(compute_selective_miou(p_sorted[:n], y_sorted[:n]) if has_seg else float("nan"))
    return np.array(acc_out), np.array(miou_out)


def auprc(s, e):
    """误分检测的 PR 曲线下面积（正类=误分）。"""
    return float(average_precision_score(e, s))


def recall_at_fpr(s, e, fpr_target=0.10):
    """误报率压到 10% 时能召回多少误分像素。"""
    fpr, tpr, _ = roc_curve(e, s)
    ok = np.where(fpr <= fpr_target)[0]
    return float(tpr[ok[-1]]) if len(ok) else 0.0


def run_one(exp_id, test_weather):
    curves, miou_curves, aps, rec10s = [], [], [], []
    for seed in SEEDS:
        model, use_unc = s16.load_model(exp_id, seed)
        if model is None or not use_unc:
            print(f"  跳过 {exp_id}_s{seed}（无模型或无不确定性头）")
            continue
        # 用 collect_frames(return_seg=True) 同时拿 s/e/pred/y，供 selective_mIoU 计算
        frames = s16.collect_frames(model, dev, weather=test_weather, return_seg=True)
        parts_s = [f[0] for f in frames if len(f[0]) > 0]
        if not parts_s:
            continue
        s = np.concatenate(parts_s)
        e = np.concatenate([f[1] for f in frames if len(f[1]) > 0])
        pred = np.concatenate([f[2] for f in frames if len(f[2]) > 0])
        y = np.concatenate([f[3] for f in frames if len(f[3]) > 0])
        acc, miou = selective_curve(s, e, pred, y)
        curves.append(acc); miou_curves.append(miou)
        aps.append(auprc(s, e)); rec10s.append(recall_at_fpr(s, e))
        print(f"  [{exp_id}_s{seed} → {test_weather}] AUPRC={aps[-1]:.4f} "
              f"recall@10%FPR={rec10s[-1]:.4f} acc(keep100%)={acc[0]:.4f}→keep90%={acc[2]:.4f} "
              f"mIoU(keep100%)={miou[0]:.4f}→keep90%={miou[2]:.4f} n={len(e)}")
    if not curves:
        return None
    return np.stack(curves), np.stack(miou_curves), np.array(aps), np.array(rec10s)


def main():
    rc_rows, sum_rows = [], []
    plot_data = {}   # test_weather -> mean acc curve (O1)
    plot_miou = {}   # test_weather -> mean mIoU curve (O1)

    targets = [("O1", "dense_fog"), ("O1", "snow"), ("O1", "rain"), ("O1", "light_fog"),
               ("A8", "dense_fog")]
    for exp_id, weather in targets:
        print(f"\n==== {exp_id} → {weather} ====")
        res = run_one(exp_id, weather)
        if res is None:
            continue
        curves, miou_curves, aps, rec10s = res
        if exp_id == "O1":
            plot_data[weather] = curves.mean(0)
            if not np.isnan(miou_curves).all():
                plot_miou[weather] = np.nanmean(miou_curves, axis=0)
        for i, keep in enumerate(KEEP):
            for seed_idx, seed in enumerate(SEEDS):
                if seed_idx < len(curves):
                    rc_rows.append({"exp_id": exp_id, "test_weather": weather,
                                    "seed": seed, "keep": keep,
                                    "removed_pct": round((1 - keep) * 100, 1),
                                    "pixel_acc": round(float(curves[seed_idx, i]), 6),
                                    "selective_miou": round(float(miou_curves[seed_idx, i]), 6)})
        gain10 = float(curves[:, 2].mean() - curves[:, 0].mean())  # keep90 - keep100
        mgain10 = float(np.nanmean(miou_curves[:, 2]) - np.nanmean(miou_curves[:, 0])) \
                  if not np.isnan(miou_curves).all() else float("nan")
        sum_rows.append({"exp_id": exp_id, "test_weather": weather,
                         "auprc_mean": round(float(aps.mean()), 4),
                         "auprc_sd": round(float(aps.std(ddof=1)), 4) if len(aps) > 1 else 0.0,
                         "recall10_mean": round(float(rec10s.mean()), 4),
                         "recall10_sd": round(float(rec10s.std(ddof=1)), 4) if len(rec10s) > 1 else 0.0,
                         "acc_gain_10pct": round(gain10, 4),
                         "miou_gain_10pct": round(mgain10, 4),
                         "n_seeds": len(aps)})
        print(f"  == 汇总 {exp_id}→{weather}: AUPRC={aps.mean():.4f}±{aps.std(ddof=1) if len(aps)>1 else 0:.4f} "
              f"recall@10%FPR={rec10s.mean():.4f} 剔除10%准确率增益={gain10:+.4f} mIoU增益={mgain10:+.4f}")

    # 落盘逐档曲线
    rc_csv = os.path.join(RES, "selective_risk_coverage.csv")
    with open(rc_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["exp_id","test_weather","seed","keep","removed_pct","pixel_acc","selective_miou"])
        w.writeheader(); w.writerows(rc_rows)
    print(f"\n逐档曲线 → {rc_csv}")

    sm_csv = os.path.join(RES, "selective_summary.csv")
    with open(sm_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["exp_id","test_weather","auprc_mean","auprc_sd",
                                          "recall10_mean","recall10_sd","acc_gain_10pct","miou_gain_10pct","n_seeds"])
        w.writeheader(); w.writerows(sum_rows)
    print(f"操作性指标 → {sm_csv}")

    # 画图：O1 四天气 risk-coverage（横轴=剔除比例，纵轴=像素准确率）
    if plot_data:
        n_ax = 2 if plot_miou else 1
        fig, axes = plt.subplots(1, n_ax, figsize=(7 * n_ax, 4.6), dpi=300)
        axes = np.atleast_1d(axes)
        labels = {"dense_fog": "浓雾（同域）", "snow": "雪（未见）",
                  "rain": "雨（未见）", "light_fog": "轻雾（未见）"}
        styles = {"dense_fog": "-", "snow": "--", "rain": "-.", "light_fog": ":"}
        removed = [(1 - k) * 100 for k in KEEP]
        for wname, curve in plot_data.items():
            axes[0].plot(removed, curve, marker="o", ms=4, lw=1.6,
                         ls=styles.get(wname, "-"), label=labels.get(wname, wname))
        axes[0].set_xlabel("剔除最不确定像素比例 (%)")
        axes[0].set_ylabel("剩余像素准确率")
        axes[0].set_title("(a) 像素准确率 risk-coverage")
        axes[0].grid(alpha=0.3); axes[0].legend(fontsize=9, loc="lower left")
        if plot_miou:
            for wname, curve in plot_miou.items():
                axes[1].plot(removed, curve, marker="s", ms=4, lw=1.6,
                             ls=styles.get(wname, "-"), label=labels.get(wname, wname))
            axes[1].set_xlabel("剔除最不确定像素比例 (%)")
            axes[1].set_ylabel("剩余像素 mIoU")
            axes[1].set_title("(b) 选择性 mIoU（回应像素准确率/mIoU 口径差异）")
            axes[1].grid(alpha=0.3); axes[1].legend(fontsize=9, loc="lower left")
        fig.suptitle("选择性预测：不确定性拒判的 risk-coverage（O1，三种子均值）")
        plt.tight_layout()
        out = os.path.join(FIG, "fig_risk_coverage.png")
        plt.savefig(out); plt.close()
        print(f"图 → {out}")
    print("\n完成 OK —— 把三个输出文件发给助手回填论文。")


if __name__ == "__main__":
    main()
