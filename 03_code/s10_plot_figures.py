# -*- coding: utf-8 -*-
"""s10 论文图表与失败案例可视化。对应操作流程 3.10 节。

输出（05_results/figures/，300 dpi）：
  fig2 主结果柱状图（各方法 mIoU，误差棒=SD）
  fig3 跨天气下降幅度对比（无增强 vs 仿真增强）
  fig4 精度—效率权衡曲线（参数量 vs mIoU 散点）
  fig5 失败案例叠加图（每种天气 2 帧：保留/判噪/误删三色）

【纪律】按帧序取前 2 帧可用的，不许挑"好看的帧"；挑帧记入「12 异常记录」。
"""
import os
import csv
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RES = os.path.join(ROOT, "05_results")
FIG = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_eval():
    rows = list(csv.DictReader(open(os.path.join(RES, "eval_summary.csv"), encoding="utf-8-sig")))
    return rows


def filter_rows(rows, exp_ids=None):
    """按 exp_id 集合过滤（None=不过滤）。

    第二轮 s15 跑完后 eval_summary 会同时含第一轮(B1/O1/A8/A3)与第二轮预训练版
    (B1pt/O1pt/A8pt/A3pt)，论文定稿时需分开画，避免同图混用。
    用法：python s10_plot_figures.py --exps B1,O1,A8,A3    （只画第一轮主结果）
          python s10_plot_figures.py --exps B1pt,O1pt,A8pt,A3pt,HEAVY  （第二轮+重型基线）
    """
    if not exp_ids:
        return rows
    s = set(exp_ids)
    return [r for r in rows if r["exp_id"] in s]


def fig2_main(rows):
    """各方法浓雾 mIoU 柱状图。"""
    agg = defaultdict(list)
    for r in rows:
        if r["test_weather"] == "dense_fog":
            agg[r["exp_id"]].append(float(r["mIoU"]))
    if not agg:
        print("无浓雾结果，跳过 fig2"); return
    ids = sorted(agg)
    means = [np.mean(agg[i]) for i in ids]
    sds = [np.std(agg[i], ddof=1) if len(agg[i]) > 1 else 0.0 for i in ids]  # 统一样本标准差(ddof=1);n=1防御
    plt.figure(figsize=(7, 4), dpi=300)
    plt.bar(ids, means, yerr=sds, capsize=4, color="steelblue")
    plt.ylabel("mIoU（浓雾）")
    plt.title("主结果对比（均值±SD，3 种子）")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig2_main.png")); plt.close()
    print("fig2_main.png ✓")


def fig3_generalization(rows=None):
    """跨天气下降对比（直接读 eval_summary.csv 的跨天气行，
    画 B1 / 本文 O1（无增强）/ 本文 A3（+仿真增强）三组柱状图；
    原 gen_summary.csv 依赖已废弃（G 系列反向组合未执行）。
    若传入 rows 已过滤（如第二轮 pt 版），则自动用对应后缀。"""
    if rows is None:
        rows = load_eval()
    W = ["snow", "rain", "light_fog"]
    def m_of(exp, w):
        vals = [float(r["mIoU"]) for r in rows
                if r["exp_id"] == exp and r["test_weather"] == w]
        return float(np.mean(vals)) if vals else np.nan
    series = [("B1（官方基线）", "B1", "steelblue"),
              ("本文 O1（无增强）", "O1", "#d95f02"),
              ("本文 A3（+仿真增强）", "A3", "#7570b3")]
    # 若过滤后的 rows 只含第二轮预训练版（pt 后缀），自动切换系列名
    ids = set(r["exp_id"] for r in rows)
    if "B1pt" in ids:
        series = [("B1pt（预训练）", "B1pt", "steelblue"),
                  ("O1pt（预训练）", "O1pt", "#d95f02"),
                  ("A3pt（预训练）", "A3pt", "#7570b3")]
    x = np.arange(len(W))
    plt.figure(figsize=(7, 4), dpi=300)
    for i, (label, exp, color) in enumerate(series):
        vals = [m_of(exp, w) for w in W]
        plt.bar(x + (i - 1) * 0.27, vals, 0.25, label=label, color=color)
        for xi, v in zip(x + (i - 1) * 0.27, vals):
            plt.text(xi, v + 0.002, "%.3f" % v, ha="center", fontsize=6)
    plt.xticks(x, ["浓雾→雪", "浓雾→雨", "浓雾→轻雾"])
    plt.ylabel("mIoU（测试集，3 种子均值）")
    plt.title("跨天气泛化（浓雾训练）")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig3_gen.png")); plt.close()
    print("fig3_gen.png ✓")


def fig4_tradeoff(rows):
    """参数量—mIoU 权衡（参数量从 04_runs 各 config.yaml 读）。"""
    pts = []
    for r in rows:
        if r["test_weather"] != "dense_fog":
            continue
        cfg = os.path.join(ROOT, "04_runs", f"{r['exp_id']}_s{r['seed']}", "config.yaml")
        if os.path.exists(cfg):
            with open(cfg) as f:
                pts.append((json.load(f)["params_M"], float(r["mIoU"]), r["exp_id"]))
    if not pts:
        print("无 config.yaml，跳过 fig4"); return
    plt.figure(figsize=(5, 4), dpi=300)
    for pm, miou, eid in pts:
        plt.scatter(pm, miou, c="steelblue")
        plt.annotate(eid, (pm, miou), fontsize=6, alpha=0.7)
    plt.xlabel("参数量 (M)")
    plt.ylabel("mIoU（浓雾）")
    plt.title("精度—效率权衡")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig4_tradeoff.png")); plt.close()
    print("fig4_tradeoff.png ✓")


def fig5_failure_cases():
    """失败案例叠加（2026-11-23 更新为不确定性头语义，对应重写后的 3.5 节）：
    每种天气按帧序取前 2 帧不挑帧；三色：正确分割=灰、误分=红、高不确定性=黄。
    模型构造与 s08 一致——从 run 目录 config.yaml 读取 width 与头部类型，
    避免写死 use_denoise_head 导致与不确定性头 checkpoint 不匹配。"""
    import torch
    from torch.utils.data import DataLoader
    from s07_train_joint import LiteUNet, RangeViewDataset, NUM_CLASSES
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = os.path.join(ROOT, "04_runs", "O1_s42")
    ckpt = os.path.join(run_dir, "best.pth")
    if not os.path.exists(ckpt):
        print("O1_s42 best.pth 不存在，先跑主实验再画 fig5"); return
    # 与 s08 相同：以训练时 config 为准（三个开关都要显式传入，
    # 否则 use_denoise_head 默认 True 会多建 noise_head 与 checkpoint 不匹配）
    width, use_den, use_unc, use_conf = 32, False, False, False
    cfg_path = os.path.join(run_dir, "config.yaml")
    if os.path.exists(cfg_path):
        import yaml
        cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
        width = int(cfg.get("width", width))
        use_den = bool(cfg.get("use_denoise_head", use_den))
        use_unc = bool(cfg.get("use_uncertainty_head", use_unc))
        use_conf = bool(cfg.get("use_conf_weight", use_conf))
    model = LiteUNet(2, NUM_CLASSES, width, use_denoise_head=use_den,
                     use_conf_weight=use_conf, use_uncertainty_head=use_unc).to(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    model.eval()
    for weather in ["dense_fog", "snow", "rain", "light_fog"]:
        ds = RangeViewDataset(weather, "test")
        for fi in range(min(2, len(ds))):  # 按帧序前 2 帧，不挑帧
            x, y, noise_gt, m = ds[fi]
            with torch.no_grad():
                seg, nout = model(x.unsqueeze(0).to(dev))
            mask = m.numpy()
            rng = x[0].numpy()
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
            plt.figure(figsize=(12, 3), dpi=300)
            vis = np.zeros((*mask.shape, 3)) + 0.85
            vis[correct] = [0.6, 0.6, 0.6]   # 灰：正确分割
            vis[unc_yellow & ~wrong] = [0.95, 0.85, 0.1]  # 黄：高不确定性区（不覆盖误分红）
            vis[wrong] = [0.9, 0.2, 0.2]     # 红：误分
            plt.imshow(vis, aspect="auto")
            plt.title(f"{weather} 帧{fi}：灰=正确分割 红=误分 黄=高不确定性")
            plt.axis("off")
            plt.tight_layout()
            out = os.path.join(FIG, f"fig5_{weather}_{fi}.png")
            plt.savefig(out); plt.close()
            print(f"{out} ✓（对应论文 3.5 失败案例可视化）")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", default="", help="逗号分隔的 exp_id 列表，只画这些配置（空=全部）")
    args = ap.parse_args()
    rows = load_eval()
    if args.exps:
        rows = filter_rows(rows, [e.strip() for e in args.exps.split(",") if e.strip()])
        print(f"已过滤，只画 {len(rows)} 条：{[e.strip() for e in args.exps.split(',') if e.strip()]}")
    fig2_main(rows)
    fig3_generalization(rows)
    fig4_tradeoff(rows)
    fig5_failure_cases()
