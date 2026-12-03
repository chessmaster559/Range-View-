# -*- coding: utf-8 -*-
"""s22 生成论文图（中文 + 英文两版），600 dpi，全部 matplotlib 干净重绘。

Sensors 图规范（instructions for authors）：
  - 图中文字只用英文；用 '-' 不用 '—'；小数点用 '.'，五位以上数字加逗号
  - 分辨率不低于 600 dpi；PNG/JPEG/TIFF；彩色 RGB

处理策略（严守数据诚信，只改语言不改数据）：
  全部从数据源 matplotlib 重绘，不再用 PIL 硬编码坐标覆盖中文（旧方案易留
  中文残影 / 白块 / 文字错位，效果差）：
  - fig1 结构 / fig2 主结果 / fig4 相关性 / fig6 risk-coverage：英文重绘
  - fig3 失败案例 / fig5 校准：模型推理重绘，中文、英文两版都输出

输出：
  英文版 05_results/figures/sensors_en/fig{1..6}_*_en.png
  中文版 05_results/figures/fig3_failure.png / fig5_calibration.png
  （fig1/fig2/fig4/fig6 的中文版由 s21 / s10 / s09 / s20 各自生成，本脚本不重复）
"""
import os, csv, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RES = os.path.join(ROOT, "05_results")
FIG = os.path.join(RES, "figures")
OUT_EN = os.path.join(FIG, "sensors_en")
os.makedirs(OUT_EN, exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DPI = 600
plt.rcParams["axes.unicode_minus"] = False  # 用 ASCII 减号 '-'


def _set_font(lang):
    if lang == "en":
        plt.rcParams["font.family"] = "DejaVu Sans"
    else:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]


def save(fig, lang, name):
    out = OUT_EN if lang == "en" else FIG
    p = os.path.join(out, name)
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  ->", name)


# ---------- Fig. 1 网络结构（英文重绘） ----------
def fig1_architecture():
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(12, 6.4))
    ax.set_xlim(0, 12); ax.set_ylim(0, 6.4); ax.axis("off")

    def box(x, y, w, h, text, fc, fs=9, tc="black"):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle="round,pad=0.015,rounding_size=0.08",
                     linewidth=1.0, edgecolor="#444444", facecolor=fc))
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, color=tc)

    def arrow(x1, y1, x2, y2, color="#444444"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                     mutation_scale=11, linewidth=1.0, color=color))

    # 标题
    ax.text(6, 6.18, "Lightweight Joint Architecture (Shared Encoder, 0.118M Parameters)",
            ha="center", va="center", fontsize=13, fontweight="bold")

    # 图例/说明：放左上角，避开右上角与解码器框
    ax.text(0.25, 6.02, "DSConv: depthwise separable conv\n/2: downsample 2x\nx2: nearest-neighbor upsample 2x",
            ha="left", va="top", fontsize=8, color="#4A4A46",
            bbox=dict(boxstyle="round,pad=0.35", fc="#F5F3EC", ec="none"))

    # ---- 编码器层 ----
    box(0.3, 2.7, 1.7, 1.0, "Range view\n2 channels\n(depth, intensity)", "#E6F1FB", fs=9)
    enc = [(2.3, "E1\nDSConv\n32"), (3.7, "E2\nDSConv/2\n64"),
           (5.1, "E3\nDSConv/2\n128"), (6.5, "E4 (bottleneck)\nDSConv/2\n256")]
    for x, t in enc:
        box(x, 2.7, 1.2, 1.0, t, "#EEEDFE", fs=8.5)
    # LiteUNet e4 is the deepest layer and feeds d3 directly; no separate bottleneck block.
    arrow(2.0, 3.2, 2.3, 3.2)
    for i in range(3):
        arrow(enc[i][0] + 1.2, 3.2, enc[i+1][0], 3.2)

    # ---- 解码器层 ----
    dec = [(7.2, "D3\nx2 + skip"), (5.7, "D2\nx2 + skip"), (4.3, "D1\nx2 + skip")]
    for x, t in dec:
        box(x, 4.3, 1.3, 0.9, t, "#FAEEDA", fs=8.5)
    box(2.4, 4.3, 1.7, 0.9, "Seg. head\n1x1 conv\n20 classes", "#FCEBEB", fs=8.5)

    # E4 (bottleneck) -> D3
    arrow(7.7, 3.5, 7.85, 4.3, color="#888780")
    # 解码器右到左
    arrow(7.2, 4.75, 7.0, 4.75)
    arrow(5.7, 4.75, 5.6, 4.75)
    # D1 -> 分割头
    arrow(4.3, 4.75, 4.1, 4.75)

    # ---- 不确定性副头（底部，绿色箭头绕过编码器）----
    box(0.3, 0.6, 3.0, 1.2, "Uncertainty head\nself-distilled entropy -> s\n(soft weighting & inference-time rejection)",
        "#E1F5EE", fs=8.5)
    arrow(4.95, 4.3, 3.3, 1.3, color="#1D9E75")

    # 底部注释
    ax.text(6, 0.22, "Note: segmentation and uncertainty heads share one encoder; the uncertainty head is enabled "
                     "after the audit criterion (0.356 < 0.80) triggers downgrade.",
            ha="center", va="center", fontsize=8, color="#5F5E5A")

    plt.tight_layout()
    save(fig, "en", "fig1_architecture_en.png")


# ---------- Fig. 2 主结果柱状（英文重绘，第一轮配置） ----------
def fig2_main():
    rows = list(csv.DictReader(open(os.path.join(RES, "eval_summary.csv"), encoding="utf-8-sig")))
    agg = defaultdict(list)
    for r in rows:
        if r["test_weather"] == "dense_fog":
            agg[r["exp_id"]].append(float(r["mIoU"]))
    # 与原图一致：第一轮主对比 11 个配置
    ids = ["A1", "A2", "A3", "A4", "A7", "A8", "B1", "B2", "B3", "B5", "O1"]
    ids = [i for i in ids if i in agg]
    means = [np.mean(agg[i]) for i in ids]
    sds = [np.std(agg[i], ddof=1) for i in ids]  # 2026-11-30 统一样本标准差(ddof=1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(ids, means, yerr=sds, capsize=4, color="steelblue")
    ax.set_ylabel("mIoU (dense fog)")
    ax.set_title("Main results (mean + SD, 3 seeds)")
    plt.tight_layout()
    save(fig, "en", "fig2_main_en.png")


# ---------- Fig. 4 相关性散点（英文重绘，数字与正文一致） ----------
def fig4_corr():
    from scipy.stats import spearmanr
    rows = list(csv.DictReader(open(os.path.join(RES, "eval_summary.csv"), encoding="utf-8-sig")))
    all_fog, f1_pts = [], []
    for r in rows:
        if r["test_weather"] != "dense_fog":
            continue
        all_fog.append(float(r["mIoU"]))
        if r["noise_F1"] not in ("", "-", "—"):
            f1_pts.append((r["exp_id"], float(r["noise_F1"]), float(r["mIoU"])))
    b1 = [float(r["mIoU"]) for r in rows if r["test_weather"] == "dense_fog" and r["exp_id"] == "B1"]
    base = float(np.mean(b1))
    pts = [(e, f1, m - base) for e, f1, m in f1_pts]
    f1s = np.array([p[1] for p in pts]); dm = np.array([p[2] for p in pts])
    rho, p = spearmanr(f1s, dm)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(f1s, dm, c="steelblue")
    for e, f1, d in pts:
        ax.annotate(e, (f1, d), fontsize=6, alpha=0.7)
    ax.axhline(0, color="gray", lw=0.5)
    ax.set_xlabel("Denoise F1"); ax.set_ylabel("dmIoU (vs B1)")
    ax.set_title("Spearman rho=%.3f (p=%.3f)" % (rho, p))
    plt.tight_layout()
    save(fig, "en", "fig4_corr_en.png")
    print("    corr rho=%.3f p=%.3f (正文 0.371/0.468)" % (rho, p))


# ---------- Fig. 6 risk-coverage（英文重绘，数据与 s20 CSV 一致） ----------
def fig6_risk_coverage():
    rows = list(csv.DictReader(open(os.path.join(RES, "selective_risk_coverage.csv"), encoding="utf-8-sig")))
    from collections import defaultdict as dd
    g = dd(lambda: dd(list))
    for r in rows:
        g[r["test_weather"]][float(r["removed_pct"])].append(float(r["pixel_acc"]))
    labels = {"dense_fog": "Dense fog (in-domain)", "snow": "Snow (unseen)",
              "rain": "Rain (unseen)", "light_fog": "Light fog (unseen)"}
    styles = {"dense_fog": "-", "snow": "--", "rain": "-.", "light_fog": ":"}
    colors = {"dense_fog": "#1f77b4", "snow": "#ff7f0e", "rain": "#2ca02c", "light_fog": "#d62728"}
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for w, d in g.items():
        xs = sorted(d); ys = [np.mean(d[x]) for x in xs]
        ax.plot(xs, ys, marker="o", ms=4, lw=1.6, ls=styles.get(w, "-"),
                color=colors.get(w), label=labels.get(w, w))
    ax.set_xlabel("Fraction of most uncertain pixels removed (%)")
    ax.set_ylabel("Accuracy of retained pixels")
    ax.set_title("Selective prediction: risk-coverage curves (O1, 3-seed mean)")
    ax.grid(alpha=0.3); ax.legend(fontsize=9, loc="lower left")
    plt.tight_layout()
    save(fig, "en", "fig6_risk_coverage_en.png")


# ---------- Fig. 3 失败案例：模型推理干净重绘（中文 + 英文两版） ----------
def fig3_failure(lang="en"):
    import torch, yaml
    from s07_train_joint import LiteUNet, RangeViewDataset, NUM_CLASSES
    _set_font(lang)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = os.path.join(ROOT, "04_runs", "O1_s42")
    ckpt = os.path.join(run_dir, "best.pth")
    if not os.path.exists(ckpt):
        print("O1_s42 best.pth 不存在，先跑主实验再画 fig3"); return
    # 与 s08/s10 一致：以训练时 config 为准（三个开关显式传入）
    width, use_den, use_unc, use_conf = 32, False, False, False
    cfg_path = os.path.join(run_dir, "config.yaml")
    if os.path.exists(cfg_path):
        cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
        width = int(cfg.get("width", width))
        use_den = bool(cfg.get("use_denoise_head", use_den))
        use_unc = bool(cfg.get("use_uncertainty_head", use_unc))
        use_conf = bool(cfg.get("use_conf_weight", use_conf))
    model = LiteUNet(2, NUM_CLASSES, width, use_denoise_head=use_den,
                     use_conf_weight=use_conf, use_uncertainty_head=use_unc).to(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    model.eval()
    ds = RangeViewDataset("dense_fog", "test")
    x, y, noise_gt, m = ds[0]
    with torch.no_grad():
        seg, nout = model(x.unsqueeze(0).to(dev))
    mask = m.numpy()
    seg_pred = seg.argmax(1).squeeze().cpu().numpy()
    valid = mask & (y.numpy() > 0)          # 类0=ignore，与 s08 口径一致
    correct = valid & (seg_pred == y.numpy())
    wrong = valid & (seg_pred != y.numpy())
    # 高不确定性：不确定性头输出 log-variance s，取本帧有效像素 s 的前 10% 分位
    unc_yellow = np.zeros_like(valid)
    if nout is not None and use_unc:
        s = nout.squeeze().cpu().numpy()
        sv = s[valid]
        if sv.size:
            thr = np.percentile(sv, 90)
            unc_yellow = valid & (s > thr)
    # 【2026-11-30 修复】四色可视化：把"误分 ∩ 高不确定"的真阳性单独标橙色，
    # 旧版先画黄(unc&~wrong)再画红(wrong)，导致所有真阳性被红色盖住，
    # 图中黄色只剩"高不确定但分对"的假阳性，视觉上削弱了副头标错的能力。
    hit = wrong & unc_yellow          # 真阳性：分错且高不确定
    fig, ax = plt.subplots(figsize=(12, 3))
    vis = np.zeros((*mask.shape, 3)) + 0.85
    vis[correct] = [0.6, 0.6, 0.6]                    # 灰：正确分割
    vis[unc_yellow & ~wrong] = [0.95, 0.85, 0.1]      # 黄：高不确定但分对(假阳性)
    vis[wrong & ~unc_yellow] = [0.9, 0.2, 0.2]        # 红：误分但低不确定(漏检)
    vis[hit] = [1.0, 0.55, 0.0]                       # 橙：误分且高不确定(真阳性)
    ax.imshow(vis, aspect="auto")
    ax.axis("off")
    title = ("Dense fog frame 0: correct gray, miss red, high-uncertainty yellow, detected-error orange"
             if lang == "en" else "dense_fog 帧0：正确灰 漏检红 高不确定黄 检出误分橙")
    ax.set_title(title)
    plt.tight_layout()
    save(fig, lang, "fig3_failure_en.png" if lang == "en" else "fig3_failure.png")


# ---------- Fig. 5 校准可靠性：模型推理干净重绘（中文 + 英文两版，O1） ----------
def fig5_calibration(lang="en"):
    import torch
    from sklearn.metrics import roc_auc_score
    import s16_calibration as s16
    _set_font(lang)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    all_s, all_e, aurocs = [], [], []
    for seed in (42, 123, 2024):
        model, use_unc = s16.load_model("O1", seed)
        if model is None or not use_unc:
            continue
        s, e = s16.collect_pixels(model, seed, dev)
        if s is None:
            continue
        all_s.append(s); all_e.append(e)
        aurocs.append(roc_auc_score(e, s) if 0 < e.sum() < len(e) else np.nan)
    if not all_s:
        print("无 O1 校准数据，先跑 s16 再画 fig5"); return
    s_cat = np.concatenate(all_s); e_cat = np.concatenate(all_e)
    auc_mean = float(np.mean(aurocs))
    auc_lo, auc_hi = s16.bootstrap_auroc(s_cat, e_cat)
    ece, bin_data = s16.compute_ece(s_cat, e_cat)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    confs = [b[0] for b in bin_data]; accs = [b[1] for b in bin_data]
    ax1.bar(confs, accs, width=0.08, alpha=0.7, color="steelblue",
            label="Accuracy" if lang == "en" else "准确率")
    ax1.plot([0, 1], [0, 1], "k--", lw=1,
             label="Perfectly calibrated" if lang == "en" else "完美校准")
    ax1.set_xlabel("Confidence" if lang == "en" else "置信度")
    ax1.set_ylabel("Empirical accuracy" if lang == "en" else "实际准确率")
    ax1.set_title(("Reliability diagram (ECE=%.3f)" if lang == "en" else "可靠性图 (ECE=%.3f)") % ece)
    ax1.legend(fontsize=8)
    ax2.set_title("AUROC=%.3f [%.3f, %.3f]" % (auc_mean, auc_lo, auc_hi))
    ax2.text(0.1, 0.5,
             " AUROC = %.4f\n 95%%CI = [%.4f, %.4f]\n ECE = %.4f"
             % (auc_mean, auc_lo, auc_hi, ece),
             fontsize=11, transform=ax2.transAxes)
    ax2.axis("off")
    fig.suptitle("O1 Uncertainty Calibration" if lang == "en" else "O1 不确定度校准")
    plt.tight_layout()
    save(fig, lang, "fig5_calibration_en.png" if lang == "en" else "fig5_calibration.png")


if __name__ == "__main__":
    print("生成论文图（中文+英文，dpi=%d）..." % DPI)
    fig1_architecture()
    fig2_main()
    fig4_corr()
    fig6_risk_coverage()
    fig3_failure("en")
    fig3_failure("cn")
    fig5_calibration("en")
    fig5_calibration("cn")
    print("全部完成 ->", OUT_EN, "和", FIG)
