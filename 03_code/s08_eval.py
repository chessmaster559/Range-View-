# -*- coding: utf-8 -*-
"""s08 统一测试集评估（每配置只调一次）+ 配对 bootstrap 95% CI。对应操作流程 3.6/3.11 节。

用法：python s08_eval.py --exp_id O1 --seed 42 --test_weather snow
输出：打印 mIoU/去噪P/R/F1/单帧时长/CI，并追加写入 05_results/eval_summary.csv
"""
import os
import csv
import json
import time
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from s07_train_joint import LiteUNet, RangeViewDataset, NUM_CLASSES, ROOT


def frame_ious(model, dl, dev, use_unc=False):
    """逐帧 mIoU 与去噪指标（供 bootstrap 配对重采样）。
    2026-11-23 修复：原实现按批循环，每 4 帧混合池化出一个"批 IoU"，
    与协议 3.11"逐帧配对"不符；改为批内逐样本计算，一帧一条记录。"""
    model.eval()
    per_frame = []
    with torch.no_grad():
        for x, y, noise, m in dl:
            x, m = x.to(dev), m.to(dev)
            seg, nout = model(x)
            pred = seg.argmax(1).cpu()
            B = x.shape[0]
            for b in range(B):                     # 逐样本，一帧一条
                mb = m[b].cpu()
                pb, yb = pred[b], y[b]
                ious = []
                for c in range(NUM_CLASSES):
                    if c == 0:
                        continue
                    p, t = (pb == c) & mb, (yb == c) & mb
                    u = (p | t).sum().item()
                    if u:
                        ious.append((p & t).sum().item() / u)
                f_miou = float(np.mean(ious)) if ious else np.nan
                f1 = np.nan
                if nout is not None and not use_unc:
                    pn = (nout[b, 0].cpu() > 0) & mb
                    tn = (noise[b] > 0) & mb
                    tp = (pn & tn).sum().item()
                    prec = tp / max(pn.sum().item(), 1)
                    rec = tp / max(tn.sum().item(), 1)
                    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
                per_frame.append((f_miou, f1))
    return per_frame


def bootstrap_ci(vals, n=None, seed=42):
    """单配置 mIoU 的 bootstrap 95% CI（帧级重采样）。

    2026-11-30 融合 GPT 版改进：次数从 configs/evaluation.yaml 统一读（默认10000，
    消除正文2000/脚本10000口径不一致）；向量化 vals[idx].mean(axis=1) 加速。
    注意：这是单配置均值 CI，与 compute_ci.py 的"组间配对差异 CI"是两个不同统计量。
    """
    if n is None:
        try:
            import config_loader as _cl
            n = int(_cl.evaluation()["statistics"]["n_bootstrap"])
        except Exception:
            n = 10000
    vals = np.array([v for v in vals if not np.isnan(v)])
    if len(vals) < 5:
        return float(np.nan), float(np.nan)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(vals), size=(n, len(vals)))
    means = vals[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def upsert_eval_summary(out_csv, row_dict, fieldnames):
    """按 (exp_id, seed, test_weather, suffix) 更新或追加，防止重评产生重复行。"""
    rows = []
    if os.path.exists(out_csv):
        with open(out_csv, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    key = (str(row_dict.get("exp_id", "")), str(row_dict.get("seed", "")),
           str(row_dict.get("test_weather", "")), str(row_dict.get("suffix", "")))
    replaced = False
    for i, r in enumerate(rows):
        rk = (str(r.get("exp_id", "")), str(r.get("seed", "")),
              str(r.get("test_weather", "")), str(r.get("suffix", "")))
        if rk == key:
            rows[i] = row_dict; replaced = True; break
    if not replaced:
        rows.append(row_dict)
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    return "更新" if replaced else "追加"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_id", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test_weather", required=True)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--no_denoise", action="store_true")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = os.path.join(ROOT, "04_runs", f"{args.exp_id}_s{args.seed}{args.suffix}")
    # 模型构造参数以训练时 config.yaml 为准（否则 use_conf_weight 默认值不一致会缺 alpha/beta）
    use_denoise = not args.no_denoise
    use_conf = True
    use_unc = False
    use_prefilter = False  # B2 两阶段：测试期必须与训练期一致地执行统计滤波
    width = args.width
    network = "lite"  # 默认 LiteUNet；重型基线 config 里 network 字段标记 "heavy"
    cfg_path = os.path.join(run_dir, "config.yaml")
    if os.path.exists(cfg_path):
        import json as _json
        cfg = _json.load(open(cfg_path, encoding="utf-8"))
        use_denoise = bool(cfg.get("use_denoise_head", use_denoise))
        use_conf = bool(cfg.get("use_conf_weight", use_conf))
        use_unc = bool(cfg.get("use_uncertainty_head", False))
        # 【2026-11-30 GPT NEW-1】测试期滤波口径必须与训练 config 一致。
        # 旧版漏读 prefilter 导致 B2 训练时滤波、测试时不滤波，A8−B2 差值口径不公。
        use_prefilter = bool(cfg.get("prefilter", False))
        # width 也以训练时 config 为准（A4 窄模型 width16，默认 32 会 size mismatch）
        width = int(cfg.get("width", width))
        network = str(cfg.get("network", "lite"))
    if "heavy" in network.lower():
        # 十倍容量对照 CAP10x（exp_id 沿用 HEAVY 以兼容数据链）
        try:
            from s17_train_heavy_baseline import HeavyRangeNet
        except ImportError:
            print("HEAVY/CAP10x 评估需要 s17_train_heavy_baseline.py，如未做该对照可忽略")
            return
        model = HeavyRangeNet(2, NUM_CLASSES, width).to(dev)
    elif "salsa" in network.lower():
        # 已发表架构对照（s23）：同协议方法对照
        try:
            from s23_train_method_baseline import SalsaNextLite
        except ImportError:
            print("SALSA 评估需要 s23_train_method_baseline.py")
            return
        model = SalsaNextLite(2, NUM_CLASSES, width).to(dev)
    elif "xyz" in network.lower():
        # B1-XYZ 通道消融（s24）：5 输入通道
        model = LiteUNet(5, NUM_CLASSES, width, use_denoise_head=False,
                         use_conf_weight=False, use_uncertainty_head=False).to(dev)
    else:
        model = LiteUNet(2, NUM_CLASSES, width,
                         use_denoise_head=use_denoise, use_conf_weight=use_conf,
                         use_uncertainty_head=use_unc).to(dev)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pth"), map_location=dev))

    # 仅去噪头模式需要伪标签作 noise 参考真值;不确定性头输出 log-variance,不算二值噪声 F1
    pseudo_dir = os.path.join(ROOT, "02_processed", "pseudolabel") if (use_denoise and not use_unc) else None
    if "xyz" in network.lower():
        from s24_ablation_xyz import XYZDataset
        ds = XYZDataset(args.test_weather, "test")
    else:
        ds = RangeViewDataset(args.test_weather, "test", pseudo_dir=pseudo_dir,
                              prefilter=use_prefilter)
    dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)

    t0 = time.time()
    per_frame = frame_ious(model, dl, dev, use_unc=use_unc)
    torch.cuda.synchronize() if dev == "cuda" else None
    ms = (time.time() - t0) / len(ds) * 1000

    mious = [f[0] for f in per_frame]
    f1s = [f[1] for f in per_frame]
    # 逐帧数值落盘：供"组间配对 bootstrap 差异 CI"（同帧重采样两配置差值）在分析阶段计算，
    # 协议 3.11 承诺的组间配对 CI 依赖本文件（单配置均值 CI 无法做配对差异）
    fi_dir = os.path.join(ROOT, "05_results", "frame_ious")
    os.makedirs(fi_dir, exist_ok=True)
    np.save(os.path.join(fi_dir, f"{args.exp_id}_s{args.seed}_{args.test_weather}{args.suffix}.npy"),
            np.array([[f[0], f[1]] for f in per_frame], dtype=np.float64))
    mean_miou = float(np.nanmean(mious))
    lo, hi = bootstrap_ci(mious)
    mean_f1 = float(np.nanmean(f1s)) if not all(np.isnan(f1s)) else ""
    print(f"[{args.exp_id}_s{args.seed} → {args.test_weather}] "
          f"mIoU={mean_miou:.4f} (95%CI {lo:.4f}~{hi:.4f}) 去噪F1={mean_f1} 单帧={ms:.1f}ms")

    out = os.path.join(ROOT, "05_results", "eval_summary.csv")
    fields = ["exp_id", "seed", "test_weather", "mIoU", "CI_lo", "CI_hi", "noise_F1", "ms_per_frame", "suffix"]
    row = dict(exp_id=args.exp_id, seed=args.seed, test_weather=args.test_weather,
               mIoU=round(mean_miou, 4), CI_lo=round(lo, 4), CI_hi=round(hi, 4),
               noise_F1=mean_f1, ms_per_frame=round(ms, 1), suffix=args.suffix)
    action = upsert_eval_summary(out, row, fields)
    print(f"已{action} → {out}（按主键去重，重评不会产生重复行）")


if __name__ == "__main__":
    main()
