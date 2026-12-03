# -*- coding: utf-8 -*-
"""s05 伪标签生成：距离—强度联合统计 + 地平面残差，两规则投票。对应操作流程 3.4 节。

输出：02_processed/pseudolabel/{帧名}.npz 含 noise(64,2048) 与 pseudolabel_stats.csv。
【适配口】INTENSITY_Z 与 PLANE_RESID：先导阶段可按数据分布微调，调后写入开工参数。
"""
import os
import csv
import numpy as np
from tqdm import tqdm

ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RV = os.path.join(ROOT, "02_processed", "rangeview")
OUT = os.path.join(ROOT, "02_processed", "pseudolabel")
os.makedirs(OUT, exist_ok=True)

INTENSITY_Z = -1.5      # 同距离环内强度 z 分数低于该值 → 疑似噪声
PLANE_RESID = 0.3       # 地平面残差阈值（米），近地点残差超阈 → 疑似噪声
GROUND_ROWS = 48        # 距离图像下半部分行（俯角大）用于地面估计


def ring_intensity_outlier(rng, inten, mask):
    """规则一：按距离环（64 行即扫描线）计算强度 z 分数，显著偏低者疑似噪声。"""
    sus = np.zeros_like(mask)
    for r in range(rng.shape[0]):
        m = mask[r]
        if m.sum() < 20:
            continue
        v = inten[r][m]
        mu, sd = v.mean(), v.std() + 1e-6
        z = (inten[r] - mu) / sd
        sus[r] = m & (z < INTENSITY_Z)
    return sus


def plane_residual_outlier(rng, mask):
    """规则二（启发式，非 RANSAC）：对距离图像下半部分做 2D 最小二乘
    d ≈ a*row + b（行号—距离线性近似），残差超阈的近地点判为疑似噪声。

    【2026-11-30 GPT 2.1 文码对齐】本实现是图像坐标下的 2D lstsq 启发式规则，
    不是正文可能暗示的 RANSAC 3D 平面拟合；论文需如实写为"行号-距离最小二乘残差规则"。
    若要升级为 RANSAC 3D 平面，须同步重生成伪标签并重训 B3（见指南 ⑤）。"""
    H, W = rng.shape
    sus = np.zeros_like(mask)
    rows = np.broadcast_to(np.arange(H)[:, None], rng.shape).astype(np.float32)
    ground = mask & (rows >= GROUND_ROWS) & (rng > 0)
    if ground.sum() < 100:
        return sus
    r_sel = rows[ground]
    d_sel = rng[ground]
    # 拟合 d ≈ a*row + b（地面行号越大俯角越大，距离呈线性趋势）
    A = np.stack([r_sel, np.ones_like(r_sel)], 1)
    coef, *_ = np.linalg.lstsq(A, d_sel, rcond=None)
    pred = coef[0] * rows + coef[1]
    resid = pred - rng  # 实际距离比地面预测近 → 残差为正
    near = mask & (rows >= GROUND_ROWS - 8)
    sus = near & (resid > PLANE_RESID)
    return sus


def main():
    stats = []
    for weather in ["dense_fog", "light_fog", "rain", "snow"]:
        wdir = os.path.join(RV, weather)
        if not os.path.isdir(wdir):
            continue
        for f in tqdm(sorted(os.listdir(wdir)), desc=weather):
            if not f.endswith(".npz"):
                continue
            z = np.load(os.path.join(wdir, f))
            rng, inten, mask = z["range"], z["intensity"], z["mask"]
            s1 = ring_intensity_outlier(rng, inten, mask)
            s2 = plane_residual_outlier(rng, mask)
            noise = (s1 & s2).astype(np.int64)  # 两规则一致才判噪声
            np.savez_compressed(os.path.join(OUT, f), noise=noise)
            stats.append([weather, f, int(mask.sum()), int(noise.sum()),
                          round(noise.sum() / max(mask.sum(), 1), 4)])
    with open(os.path.join(OUT, "pseudolabel_stats.csv"), "w", newline="", encoding="utf-8-sig") as fp:
        w = csv.writer(fp)
        w.writerow(["天气", "帧", "有效像素", "伪噪声点数", "伪噪声占比"])
        w.writerows(stats)
    print(f"完成 → {OUT}\n下一步：按操作流程 3.4 节做 200 帧×50 点人工抽检，填「9 伪标签抽检」")


if __name__ == "__main__":
    main()
