# -*- coding: utf-8 -*-
"""compute_ci.py — 配对 bootstrap 差异置信区间（可复现性材料）。

把论文核心统计（"A8 显著优于 B2，Δ+0.0072"这类组间配对差异 CI）封装成独立脚本，
输入两个配置的逐帧 mIoU（来自 s08_eval.py 落盘的 05_results/frame_ious/*.npy），
输出配对差异 Δ 与 95% bootstrap CI，种子写死（42），与 frozen_config 哈希一起
作为可复现性材料，供审稿人一键复现核心统计量。

【2026-11-30 统计方法修正 — 伪重复(pseudoreplication)】
旧实现把三种子的逐帧差值 np.concatenate 成 3N 个样本当独立同分布重采样，
但同一测试帧在三种子下的误差高度相关，有效样本量虚增 3 倍，CI 人为变窄。
新实现：先对每一帧跨 3 个种子取平均（保留 N 个独立帧差值），
再对这 N 个帧差值做 bootstrap——与 s08 的帧级口径一致。
同时输出旧口径结果作对照，便于核查；论文正文以新口径为准。

用法：
    python compute_ci.py --exp_a A8 --exp_b B2 --test_weather dense_fog
    python compute_ci.py --exp_a O1 --exp_b B1 --test_weather dense_fog

输出：逐种子 Δ、跨种子逐帧均值 Δ、bootstrap 95% CI（10000 次，seed=42）。
"""
import os
import sys
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config_loader as CL

ROOT = CL.ROOT
FI_DIR = os.path.join(ROOT, "05_results", "frame_ious")
SEEDS = tuple(CL.train()["train"]["seeds"])
# 2026-11-30 玻尔 P0-3：重采样次数/DDof 从 configs/evaluation.yaml 统一读，
# 不再脚本写死 10000 而正文写 2000。
N_BOOT = int(CL.evaluation()["statistics"]["n_bootstrap"])
RNG_SEED = 42
PCI = CL.evaluation()["paired_ci"]
PRIMARY = f"{PCI['primary_comparison'].split('_vs_')[0]}_vs_{PCI['primary_comparison'].split('_vs_')[1]}"


def load_frame_miou(exp_id, seed, test_weather):
    """读取某配置某种子的逐帧 mIoU（第一列），返回去掉 NaN 的数组。"""
    f = os.path.join(FI_DIR, f"{exp_id}_s{seed}_{test_weather}.npy")
    if not os.path.exists(f):
        raise FileNotFoundError(f"缺逐帧文件: {f}\n先跑 s08_eval.py --exp_id {exp_id} "
                                f"--seed {seed} --test_weather {test_weather}")
    arr = np.load(f)[:, 0].astype(np.float64)  # 第一列 = 逐帧 mIoU
    return arr[~np.isnan(arr)]


def paired_bootstrap_ci(diff_flat, n=N_BOOT, seed=RNG_SEED):
    """对逐帧配对差异做 bootstrap 95% CI（同帧重采样，帧为独立单元）。"""
    rng = np.random.RandomState(seed)
    means = [rng.choice(diff_flat, len(diff_flat), replace=True).mean() for _ in range(n)]
    lo = float(np.percentile(means, 2.5))
    hi = float(np.percentile(means, 97.5))
    return lo, hi


def main():
    ap = argparse.ArgumentParser(description="配对 bootstrap 差异 CI（组间对比可复现）")
    ap.add_argument("--exp_a", required=True, help="配置 A（如 A8）")
    ap.add_argument("--exp_b", required=True, help="配置 B（如 B2）")
    ap.add_argument("--test_weather", required=True, help="测试天气（如 dense_fog）")
    args = ap.parse_args()

    # 逐种子配对差异（同帧：两配置在同一测试集上逐帧一一对应）
    diffs = []
    for seed in SEEDS:
        a = load_frame_miou(args.exp_a, seed, args.test_weather)
        b = load_frame_miou(args.exp_b, seed, args.test_weather)
        n = min(len(a), len(b))
        d = a[:n] - b[:n]
        diffs.append(d)
        print(f"[s{seed}] {args.exp_a}={a[:n].mean():.4f} {args.exp_b}={b[:n].mean():.4f} "
              f"Δ={d.mean():+.4f} (n={n})")

    m = min(len(d) for d in diffs)
    per_seed = [d[:m] for d in diffs]

    # ===== 新口径（论文采用）：逐帧跨种子平均，帧为独立单元，无伪重复 =====
    D_frame = np.mean(per_seed, axis=0)              # (N,) 每帧一个跨种子平均差值
    lo, hi = paired_bootstrap_ci(D_frame)
    delta = float(D_frame.mean())
    print(f"\n[正确口径] 跨种子逐帧均值 Δ = {delta:+.4f}  (95% CI [{lo:+.4f}, {hi:+.4f}], "
          f"{N_BOOT} 次重采样, seed={RNG_SEED}, N={m} 帧)")
    sig = "显著（CI 不含零）" if (lo > 0 or hi < 0) else "不显著（CI 含零）"
    pair = f"{args.exp_a}_vs_{args.exp_b}"
    role = "【预先指定的主比较】" if pair == PRIMARY else "【探索性分析,多重比较未校正】"
    print(f"结论：{args.exp_a} vs {args.exp_b} 差异 {sig}  {role}")
    # 判定原则（玻尔 P0-3）：CI 跨零就不得写"显著优于"，以新口径为准。
    if not (lo > 0 or hi < 0):
        print("  ⚠ CI 跨零：论文不得表述为'显著优于'，应改为'点估计较高但差异不显著'。")

    # ===== 旧口径对照（仅核查用，不用于论文）：三种子拼接 = 伪重复 =====
    D_old = np.concatenate(per_seed)
    lo_o, hi_o = paired_bootstrap_ci(D_old)
    print(f"[旧口径-伪重复] Δ = {D_old.mean():+.4f}  CI [{lo_o:+.4f}, {hi_o:+.4f}]  "
          f"(3N={len(D_old)}, 仅供核查，勿用于论文)")
    print(f"  注：旧口径 CI 宽度 {(hi_o-lo_o):.4f} vs 正确口径 {(hi-lo):.4f}，"
          f"虚窄 {100*(1-(hi_o-lo_o)/(hi-lo)):.0f}%")


def holm_batch(pairs, test_weather, alpha=0.05):
    """多配置比较的 Holm-Bonferroni 校正（可选确证模式）。

    pairs: [("A8","B2"), ("O1","B1"), ...]。对每对算正确口径 CI，
    用 bootstrap 分布估计双尾 p，再按 Holm 逐步校正。输出校正后显著性。
    默认论文只用主比较 A8 vs B2，其余标探索性；此模式供需要确证时使用。
    """
    from math import inf
    rows = []
    for a, b in pairs:
        diffs = []
        for seed in SEEDS:
            x = load_frame_miou(a, seed, test_weather); y = load_frame_miou(b, seed, test_weather)
            n = min(len(x), len(y)); diffs.append(x[:n] - y[:n])
        m = min(len(d) for d in diffs)
        D = np.mean([d[:m] for d in diffs], axis=0)
        rng = np.random.RandomState(RNG_SEED)
        boots = np.array([rng.choice(D, len(D), replace=True).mean() for _ in range(N_BOOT)])
        delta = float(D.mean()); lo, hi = np.percentile(boots, [2.5, 97.5])
        # 双尾 p：bootstrap 分布中跨过 0 的比例（零假设 delta=0 的近似）
        p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
        p = max(min(p, 1.0), 1.0 / N_BOOT)
        rows.append(dict(pair=f"{a}_vs_{b}", delta=delta, lo=float(lo), hi=float(hi), p=p))
    rows.sort(key=lambda r: r["p"])
    m_total = len(rows)
    for i, r in enumerate(rows):
        thresh = alpha / (m_total - i)
        r["holm_thresh"] = thresh
        r["holm_sig"] = r["p"] < thresh
        print(f"{r['pair']:16s} Δ={r['delta']:+.4f} CI[{r['lo']:+.4f},{r['hi']:+.4f}] "
              f"p={r['p']:.4f} Holm阈值={thresh:.4f} → {'显著' if r['holm_sig'] else '不显著'}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--holm", action="store_true", help="批量 Holm 校正模式")
    ap.add_argument("--pairs", default="", help="holm 模式的配置对，分号分隔：A8:B2;O1:B1")
    pre, _ = ap.parse_known_args()
    if pre.holm:
        pairs = [tuple(x.split(":")) for x in pre.pairs.split(";") if ":" in x]
        if not pairs:
            pairs = [("A8", "B2"), ("O1", "B1"), ("B5", "B1"), ("A3", "O1")]
        holm_batch(pairs, "dense_fog", alpha=float(PCI["holm_alpha"]))
    else:
        main()
