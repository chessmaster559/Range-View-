# -*- coding: utf-8 -*-
"""s16 不确定度校准：帧级聚类 bootstrap AUROC + 修复后 ECE + 验证集温度缩放对照。

【2026-11-30 融合 GPT 代码包的最优算法 + 保留本项目配置驱动】
吸收 GPT 版的三项实质改进：
  1. cluster_bootstrap_auroc()：按物理帧做聚类 bootstrap，且【三种子像素全部按帧聚合】
     （旧版只用种子0的帧，样本量浪费）；点估计与 CI 用同一全集聚合口径。
     用直方图计数把 10000 次重采样做成矩阵乘法，秒级完成。
  2. compute_ece(): conf = exp(-clip(s, 0, None))，s 是预测熵(非负)，下限截0，
     与 s07 训练期 exp(-s) 软加权完全一致（GPT 审计的 P0-2 真实 bug）。
  3. 验证集拟合温度/Platt 缩放、测试集输出 ECE_cal 对照——
     标准校准流程，严格 val 拟合/test 评估，不碰模型选择。
保留本项目：config_loader 统一配置(PROJECT_ROOT)、跨天气 AUROC、中文输出、run_signature。
"""
import os, sys, csv
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

try: sys.stdout.reconfigure(encoding="utf-8")
except: pass
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config_loader as CL
from s07_train_joint import LiteUNet, RangeViewDataset, NUM_CLASSES

ROOT = CL.ROOT
RUNS = os.path.join(ROOT, "04_runs")
RES = os.path.join(ROOT, "05_results")
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)
SEEDS = tuple(CL.train()["train"]["seeds"])
EVAL = CL.evaluation()
STAT = EVAL["statistics"]
N_BOOT = int(STAT["n_bootstrap"])            # 10000（配置统一）
CAL = EVAL["calibration"]
N_BINS = int(CAL["ece_bins"])
LOW_FRAME = int(CAL["low_frame_warning"])


def load_model(exp_id, seed):
    run_dir = os.path.join(RUNS, f"{exp_id}_s{seed}")
    if not os.path.exists(os.path.join(run_dir, "best.pth")):
        return None, False
    import yaml
    cfg = yaml.safe_load(open(os.path.join(run_dir, "config.yaml"), encoding="utf-8"))
    model = LiteUNet(2, NUM_CLASSES, int(cfg.get("width", 32)),
                     use_denoise_head=bool(cfg.get("use_denoise_head", False)),
                     use_conf_weight=bool(cfg.get("use_conf_weight", False)),
                     use_uncertainty_head=bool(cfg.get("use_uncertainty_head", False)))
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pth"), map_location="cpu"))
    model.eval()
    return model, bool(cfg.get("use_uncertainty_head", False))


def collect_frames(model, dev, weather="dense_fog", split="test", return_seg=False):
    """按物理帧收集 (s_frame, e_frame[, pred, y])，保留帧边界供聚类 bootstrap。"""
    model.to(dev)
    ds = RangeViewDataset(weather, split)
    dl = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)
    frames = []
    with torch.no_grad():
        for x, y, noise, m in dl:
            seg, nout = model(x.to(dev))
            if nout is None:
                continue
            pred = seg.argmax(1).cpu()
            for b in range(x.shape[0]):
                valid = m[b].bool() & (y[b] > 0)
                if not valid.any():
                    empty = (np.empty(0, np.float32), np.empty(0, bool))
                    frames.append(empty + ((np.empty(0, np.int64), np.empty(0, np.int64)) if return_seg else ()))
                    continue
                vk = valid.numpy()
                sb = nout[b, 0].cpu().numpy()[vk].astype(np.float32)
                eb = (pred[b].numpy() != y[b].numpy())[vk]
                if return_seg:
                    frames.append((sb, eb, pred[b].numpy()[vk], y[b].numpy()[vk]))
                else:
                    frames.append((sb, eb))
    return frames


def collect_pixels(model, seed, dev, weather="dense_fog", split="test"):
    """兼容接口：拼接 collect_frames 的全集 (s,e)（供温度缩放 val 拟合）。"""
    frames = collect_frames(model, dev, weather, split, return_seg=False)
    parts_s = [f[0] for f in frames if len(f[0]) > 0]
    parts_e = [f[1] for f in frames if len(f[1]) > 0]
    if not parts_s:
        return None, None
    return np.concatenate(parts_s), np.concatenate(parts_e)


def _hist_auroc_from_counts(pos_counts, neg_counts):
    """分箱计数上的精确 AUROC（升序 score），用于快速聚类 bootstrap。"""
    tp = pos_counts.sum(); tn = neg_counts.sum()
    if tp <= 0 or tn <= 0:
        return np.nan
    neg_below = np.cumsum(neg_counts) - neg_counts
    return float((pos_counts * (neg_below + 0.5 * neg_counts)).sum() / (tp * tn))


def cluster_bootstrap_auroc(frames_by_seed, n=N_BOOT, seed=42, n_bins=2048):
    """物理帧聚类 bootstrap AUROC（三种子全部按帧聚合）。

    frames_by_seed: list[list[(s,e)]]，每个种子对应同一物理帧序列。
    返回 (point_auroc, lo, hi)。点估计与 CI 用全口径（无子采样、无伪重复）。
    """
    n_frames = len(frames_by_seed[0])
    if n_frames == 0:
        return float("nan"), float("nan"), float("nan")
    for fs in frames_by_seed:
        if len(fs) != n_frames:
            raise ValueError(f"帧数不一致: {len(fs)} vs {n_frames}")
    frame_s, frame_e = [], []
    for fi in range(n_frames):
        s_fi = np.concatenate([fs[fi][0] for fs in frames_by_seed if len(fs[fi][0]) > 0])
        e_fi = np.concatenate([fs[fi][1] for fs in frames_by_seed if len(fs[fi][1]) > 0])
        frame_s.append(s_fi); frame_e.append(e_fi)
    s_all = np.concatenate(frame_s); e_all = np.concatenate(frame_e)
    if e_all.sum() == 0 or e_all.sum() == len(e_all):
        return float("nan"), float("nan"), float("nan")
    point = float(roc_auc_score(e_all, s_all))
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.quantile(s_all, qs))
    if len(edges) < 3:
        return point, point, point
    nb = len(edges) - 1
    pos_h = np.zeros((n_frames, nb), np.float64); neg_h = np.zeros((n_frames, nb), np.float64)
    for fi in range(n_frames):
        if len(frame_s[fi]) == 0:
            continue
        bins = np.searchsorted(edges[1:-1], frame_s[fi], side="right")
        pos_h[fi] = np.bincount(bins[frame_e[fi]], minlength=nb)
        neg_h[fi] = np.bincount(bins[~frame_e[fi]], minlength=nb)
    rng = np.random.RandomState(seed)
    aucs = []
    for _ in range(n):
        idx = rng.randint(0, n_frames, size=n_frames)
        w = np.bincount(idx, minlength=n_frames).astype(np.float64)
        val = _hist_auroc_from_counts(w @ pos_h, w @ neg_h)
        if not np.isnan(val):
            aucs.append(val)
    if not aucs:
        return point, float("nan"), float("nan")
    return point, float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def compute_ece(s, e, n_bins=N_BINS):
    """ECE：conf = exp(-clip(s, 0, None))，与训练期 exp(-s) 一致（s=预测熵非负）。"""
    conf = np.exp(-np.clip(np.asarray(s, np.float64), 0.0, None))
    correct = 1.0 - np.asarray(e, np.float64)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0; bin_data = []; n_total = max(len(e), 1)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == n_bins - 1 else (conf >= lo) & (conf < hi)
        n = int(mask.sum())
        if n:
            acc = float(correct[mask].mean()); cm = float(conf[mask].mean())
            ece += (n / n_total) * abs(acc - cm)
            bin_data.append((cm, acc, n, abs(acc - cm)))
        else:
            bin_data.append((0, 0, 0, 0))
    return float(ece), bin_data


def compute_ece_from_conf(conf, e, n_bins=N_BINS):
    """对任意置信度数组算 ECE（温度缩放后评估用）。"""
    correct = 1.0 - np.asarray(e, np.float64)
    edges = np.linspace(0, 1, n_bins + 1); ece = 0.0; n_total = max(len(e), 1)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == n_bins - 1 else (conf >= lo) & (conf < hi)
        n = int(mask.sum())
        if n:
            ece += (n / n_total) * abs(correct[mask].mean() - float(conf[mask].mean()))
    return float(ece)


def fit_temperature_scaling(s_val, e_val):
    """验证集拟合 Platt 缩放 p = sigmoid(a*(-s)+b)（标准校准，val拟合/test评估）。"""
    from scipy.optimize import minimize
    correct = 1.0 - np.asarray(e_val, np.float64)
    x = -np.clip(np.asarray(s_val, np.float64), -10, 10)
    if len(x) > 200000:
        sel = np.random.RandomState(42).choice(len(x), 200000, replace=False)
        x, correct = x[sel], correct[sel]
    def nll(params):
        a, b = params
        p = 1 / (1 + np.exp(-np.clip(a * x + b, -30, 30)))
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return -np.mean(correct * np.log(p) + (1 - correct) * np.log(1 - p))
    res = minimize(nll, x0=np.array([1.0, 0.0]), method="BFGS")
    return float(res.x[0]), float(res.x[1])


def plot_reliability(bin_data, exp_id, auroc, auroc_ci, ece):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), dpi=300)
    confs = [b[0] for b in bin_data]; accs = [b[1] for b in bin_data]
    ax1.bar(confs, accs, width=0.08, alpha=0.7, color="steelblue", label="Accuracy")
    ax1.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
    ax1.set_xlabel("Confidence exp(-clip(s,0))"); ax1.set_ylabel("Empirical accuracy")
    ax1.set_title(f"Reliability (ECE={ece:.3f})"); ax1.legend(fontsize=8)
    ax2.set_title(f"AUROC={auroc:.3f} [{auroc_ci[0]:.3f},{auroc_ci[1]:.3f}]")
    ax2.text(0.1, 0.5, f" AUROC = {auroc:.4f}\n 95%CI = [{auroc_ci[0]:.4f}, {auroc_ci[1]:.4f}]\n ECE = {ece:.4f}",
             fontsize=11, transform=ax2.transAxes)
    ax2.axis("off")
    plt.suptitle(f"{exp_id} uncertainty calibration")
    plt.tight_layout()
    out = os.path.join(FIG, f"fig_cal_{exp_id}.png")
    plt.savefig(out); plt.close()
    print(f"  图 → {out}")


def run_target(exp_id, weather, dev):
    frames_by_seed, val_s, val_e, seed_aurocs = [], [], [], []
    for seed in SEEDS:
        model, use_unc = load_model(exp_id, seed)
        if model is None or not use_unc:
            continue
        frames = collect_frames(model, dev, weather=weather, split="test")
        if not frames:
            continue
        frames_by_seed.append(frames)
        s_seed = np.concatenate([f[0] for f in frames if len(f[0]) > 0])
        e_seed = np.concatenate([f[1] for f in frames if len(f[1]) > 0])
        auc = roc_auc_score(e_seed, s_seed) if 0 < e_seed.sum() < len(e_seed) else np.nan
        seed_aurocs.append(auc)
        print(f"  [{exp_id}_s{seed}→{weather}] AUROC={auc:.4f} 帧={len(frames)} 误分率={e_seed.mean():.2%}")
        vs, ve = collect_pixels(model, seed, dev, weather=weather, split="val")
        if vs is not None:
            val_s.append(vs); val_e.append(ve)
    if not frames_by_seed:
        return None
    auc_point, lo, hi = cluster_bootstrap_auroc(frames_by_seed)
    s_cat = np.concatenate([f[0] for fs in frames_by_seed for f in fs if len(f[0]) > 0])
    e_cat = np.concatenate([f[1] for fs in frames_by_seed for f in fs if len(f[1]) > 0])
    ece, bin_data = compute_ece(s_cat, e_cat)
    ece_cal = ""
    if val_s:
        a_cal, b_cal = fit_temperature_scaling(np.concatenate(val_s), np.concatenate(val_e))
        z = np.clip(a_cal * (-np.clip(s_cat, -10, 10)) + b_cal, -30, 30)
        conf_cal = 1 / (1 + np.exp(-z))
        ece_cal = round(compute_ece_from_conf(conf_cal, e_cat), 4)
    n_frames = len(frames_by_seed[0])
    unstable = n_frames < LOW_FRAME
    return dict(auc_point=auc_point, auc_seed_mean=float(np.nanmean(seed_aurocs)),
                auc_sd=float(np.nanstd(seed_aurocs, ddof=STAT["std_ddof"])),
                lo=lo, hi=hi, ece=ece, ece_cal=ece_cal, bin_data=bin_data,
                n_frames=n_frames, unstable=unstable)


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    targets = ["O1", "A8", "O1pt", "O1joint", "A3joint", "O1lightfog"]
    results = []
    for exp_id in targets:
        r = run_target(exp_id, "dense_fog", dev)
        if r is None:
            continue
        verdict = "副头携带真实误分信息（AUROC>0.7）" if r["auc_point"] > 0.7 else \
                  "弱信息（0.6~0.7）" if r["auc_point"] > 0.6 else "接近随机（≤0.6）"
        if r["unstable"]:
            verdict += f"；仅{r['n_frames']}帧估计不稳定"
        print(f"== {exp_id}: AUROC={r['auc_point']:.4f} (种子均{r['auc_seed_mean']:.4f}±{r['auc_sd']:.4f}) "
              f"帧级CI[{r['lo']:.4f},{r['hi']:.4f}] ECE={r['ece']:.4f} ECE_cal={r['ece_cal']} → {verdict}")
        plot_reliability(r["bin_data"], exp_id, r["auc_point"], (r["lo"], r["hi"]), r["ece"])
        results.append({"exp_id": exp_id, "auroc": round(r["auc_point"], 4),
                        "auroc_seed_mean": round(r["auc_seed_mean"], 4),
                        "auroc_sd": round(r["auc_sd"], 4),
                        "auroc_ci_lo": round(r["lo"], 4), "auroc_ci_hi": round(r["hi"], 4),
                        "ece": round(r["ece"], 4), "ece_platt": r["ece_cal"],
                        "n_frames": r["n_frames"], "verdict": verdict})
    out_csv = os.path.join(RES, "calibration_summary.csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["exp_id","auroc","auroc_seed_mean","auroc_sd",
                                          "auroc_ci_lo","auroc_ci_hi","ece","ece_platt","n_frames","verdict"])
        w.writeheader(); w.writerows(results)
    print(f"\n校准汇总 → {out_csv}")

    print("\n==== 跨天气 AUROC（帧级聚类 bootstrap）====")
    cross_csv = os.path.join(RES, "calibration_cross_weather.csv")
    cross_results = []
    for cw in ("snow", "rain", "light_fog"):
        r = run_target("O1", cw, dev)
        if r is None:
            continue
        cross_results.append({"train_weather": "dense_fog", "test_weather": cw,
                              "auroc": round(r["auc_point"], 4),
                              "auroc_ci_lo": round(r["lo"], 4), "auroc_ci_hi": round(r["hi"], 4),
                              "n_frames": r["n_frames"],
                              "note": "估计不稳定(帧数<30)" if r["unstable"] else ""})
        print(f"  == O1→{cw}: AUROC={r['auc_point']:.4f} CI[{r['lo']:.4f},{r['hi']:.4f}] 帧={r['n_frames']}"
              + (" [不稳定]" if r["unstable"] else ""))
    with open(cross_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["train_weather","test_weather","auroc","auroc_ci_lo",
                                          "auroc_ci_hi","n_frames","note"])
        w.writeheader(); w.writerows(cross_results)
    sig = CL.save_run_signature(os.path.join(RES, "calibration_run"),
                                extra={"mode": "frame_cluster_bootstrap", "n_boot": N_BOOT})
    print(f"\n跨天气 → {cross_csv}\n运行签名 → {sig}\n完成 OK。")


if __name__ == "__main__": main()
