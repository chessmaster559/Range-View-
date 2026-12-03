# -*- coding: utf-8 -*-
"""s02 点云 → range-view 距离图像投影（GPU 加速版）。

【2026-11-30 重构 — 玻尔 P0-1：按传感器分别处理投影与强度】
旧版所有数据集共用 FOV_UP=3.0/FOV_DOWN=-25.0 且只用俯角推算行号，存在两类错位：
  1) SemanticSTF 原始数据第5列就是 ring 线号(0-63，实测唯一值正好64个)，旧版 pc[:,:4]
     丢弃该列改用俯角推算；实测 ring0≈-22.45°、ring63≈+2.68°，与写死 FOV(3,-25) 不一致。
  2) WADS 无 ring 列且 pitch∈[-24.94°,+14.84°]（实测），与 STF∈[-22.7°,+5.89°] 完全不同，
     套用 STF 的 FOV 会把 +3° 以上点挤到第0行。
新实现：
  - 每个数据集从 configs/datasets.yaml 读独立 fov/分辨率/线数/强度缩放/标签映射；
  - STF 有 ring 列时按 line 号直接映射行号(row=H-1-ring)，不依赖俯角；
  - 视场外点记录并【剔除】，不再 clip 到边缘行；
  - 强度归一化参数来自传感器定义（STF/WADS 原始 0-255 → /255；KITTI 已 0-1 不除）；
  - 每数据集输出 5 项诊断：俯角/强度分位数、每行有效像素数、视场外丢弃数、边缘堆积检查；
  - 投影配置哈希写入 02_processed/projection_signature.json，随结果留档。

输出 npz 格式不变（range/intensity/label/snow/mask 五张 HxW），保证 s07 加载兼容。
用法：python s02_project_lidar.py            # 全量重投影（会覆盖旧 npz）
      python s02_project_lidar.py --check    # 只跑诊断，不写 npz（先验证配置正确）
"""
import os
import csv
import sys
import time
import json
import argparse
import numpy as np
import torch
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config_loader as CL

ROOT = CL.ROOT
DATA = os.path.join(ROOT, "01_data")
OUT = os.path.join(ROOT, "02_processed", "rangeview")
os.makedirs(OUT, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[s02] 投影设备: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else ""))


# ---------------- 数据读取（按传感器配置） ----------------
def load_frame(path, cfg):
    """读一帧 → dict(pc(N,4) xyz+intensity[已归一化], ring|None, pitch_deg, label|None, snow|None)。

    强度与标签口径全部来自 cfg（configs/datasets.yaml），不再在脚本里写死。
    """
    arr = np.fromfile(path, dtype=np.float32)
    ch = int(cfg["channels"])
    arr = arr.reshape(-1, ch)
    pc = arr[:, :4].copy()                       # xyz + raw intensity
    # 强度归一化：参数来自传感器定义/训练集统计，绝不使用测试集分布
    pc[:, 3] = pc[:, 3] / float(cfg["intensity_scale"])
    ring = arr[:, int(cfg["ring_col"])].astype(np.int64) if cfg.get("ring_col") is not None else None
    # 俯角（诊断 + 无 ring 数据集的投影依据）
    xyz = pc[:, :3]
    depth = np.linalg.norm(xyz, axis=1)
    pitch_deg = np.degrees(np.arcsin(np.clip(xyz[:, 2] / np.maximum(depth, 1e-6), -1, 1)))

    label = None
    lab_file = path.replace("velodyne", "labels").replace(".bin", ".label")
    if os.path.exists(lab_file):
        raw = np.fromfile(lab_file, dtype=np.uint32)
        bits = int(cfg.get("label_low_bits", 16))
        label = (raw & ((1 << bits) - 1)).astype(np.int64)   # 取低16位语义类（修复 raw>>16 旧bug）
    snow = None
    snow_labels = cfg.get("snow_labels") or []
    if snow_labels and label is not None:
        snow = np.isin(label, snow_labels).astype(np.int64)
    return dict(pc=pc, ring=ring, pitch_deg=pitch_deg, label=label, snow=snow)


def _row_index(pitch_deg, ring, cfg, H):
    """计算每个点的目标行号 + 视场有效掩码。ring 优先；否则按俯角。视场外返回 mask=False。"""
    if ring is not None:
        row = H - 1 - ring                       # ring0=最底行, ring63=最顶行（Velodyne惯例）
        valid = (row >= 0) & (row < H)
        return row.astype(np.int64), valid
    fov_up = float(cfg["fov_up"]); fov_down = float(cfg["fov_down"])
    # 原公式：pitch=fov_up → row0；pitch=fov_down → rowH
    row = np.floor((1.0 - (pitch_deg + abs(fov_down)) / (abs(fov_down) + fov_up)) * H)
    valid = (pitch_deg >= fov_down) & (pitch_deg <= fov_up) & (row >= 0) & (row < H)
    return row.astype(np.int64), valid


# ---------------- GPU 投影核心（保留两步 amin 最近回波，已验证确定性） ----------------
def project_gpu(pc, label, snow, row, valid, H, W):
    """pc:(N,4) 已在GPU且强度已归一化；row/valid:(N,) 已在GPU。返回 5 张 (H,W) GPU tensor。"""
    xyz = pc[:, :3]
    inten = pc[:, 3]
    depth = torch.linalg.vector_norm(xyz, dim=1)
    yaw = -torch.atan2(xyz[:, 1], xyz[:, 0])

    # 视场外点剔除：只保留 valid 的点参与栅格化（不再 clamp 到边缘行）
    keep = valid
    r = row[keep]; d = depth[keep]; it = inten[keep]
    lab_t = label[keep] if label is not None else None
    snw_t = snow[keep] if snow is not None else None
    px = torch.floor((yaw[keep] + np.pi) / (2.0 * np.pi) * W).long() % W
    lin = r * W + px
    N = r.numel()

    best_depth = torch.full((H * W,), float('inf'), device=pc.device, dtype=torch.float32)
    best_depth.scatter_reduce_(0, lin, d, reduce='amin', include_self=True)
    grid_valid = torch.isfinite(best_depth)
    match = d == best_depth[lin]
    lin_m = lin[match]
    idx_m = torch.nonzero(match).flatten().float()
    best_idx_m = torch.full((H * W,), float('inf'), device=pc.device, dtype=torch.float32)
    best_idx_m.scatter_reduce_(0, lin_m, idx_m, reduce='amin', include_self=True)
    best_idx = torch.where(grid_valid, best_idx_m, torch.zeros_like(best_idx_m)).long().clamp(0, max(N - 1, 0))

    rng = torch.where(grid_valid, d[best_idx], 0.0).view(H, W).float()
    out_it = torch.where(grid_valid, it[best_idx], 0.0).view(H, W).float()
    mask = grid_valid.view(H, W)
    if lab_t is not None:
        lab = torch.where(grid_valid, lab_t[best_idx], torch.zeros_like(lab_t)).view(H, W).long()
    else:
        lab = torch.zeros((H, W), device=pc.device, dtype=torch.long)
    if snw_t is not None:
        snw = torch.where(grid_valid, snw_t[best_idx], torch.zeros_like(snw_t)).view(H, W).long()
    else:
        snw = torch.zeros((H, W), device=pc.device, dtype=torch.long)
    return rng, out_it, lab, snw, mask


def project_cpu(pc, label, snow, row, valid, H, W):
    """无 CUDA 的 numpy 回退版，与 GPU 版严格镜像。"""
    xyz = pc[:, :3]; inten = pc[:, 3]
    depth = np.linalg.norm(xyz, axis=1)
    yaw = -np.arctan2(xyz[:, 1], xyz[:, 0])
    r = row[valid]; d = depth[valid]; it = inten[valid]
    lab_t = label[valid] if label is not None else None
    snw_t = snow[valid] if snow is not None else None
    px = np.floor((yaw[valid] + np.pi) / (2 * np.pi) * W).astype(int) % W
    lin = r * W + px
    N = len(r)
    best_depth = np.full(H * W, np.inf, np.float32)
    if N: np.minimum.at(best_depth, lin, d)
    grid_valid = np.isfinite(best_depth)
    match = d == best_depth[lin] if N else np.zeros(0, bool)
    lin_m = lin[match]
    idx_m = np.nonzero(match)[0].astype(np.float32)
    best_idx_m = np.full(H * W, np.inf, np.float32)
    if len(lin_m): np.minimum.at(best_idx_m, lin_m, idx_m)
    best_idx = np.where(grid_valid, best_idx_m, 0).astype(np.int64).clip(0, max(N - 1, 0))
    rng = np.where(grid_valid, d[best_idx], 0).astype(np.float32).reshape(H, W)
    out_it = np.where(grid_valid, it[best_idx], 0).astype(np.float32).reshape(H, W)
    mask = grid_valid.reshape(H, W)
    lab = np.where(grid_valid, lab_t[best_idx], 0).astype(np.int64).reshape(H, W) if lab_t is not None else np.zeros((H, W), np.int64)
    snw = np.where(grid_valid, snw_t[best_idx], 0).astype(np.int64).reshape(H, W) if snw_t is not None else np.zeros((H, W), np.int64)
    return rng, out_it, lab, snw, mask


# ---------------- 单组处理 + 5项诊断 ----------------
def run(ds_dir, group, ds_name, cfg, check_only=False):
    H = int(cfg["height"]); W = int(cfg["width"])
    out_dir = os.path.join(OUT, group)
    if not check_only:
        os.makedirs(out_dir, exist_ok=True)
    ratios, n = [], 0
    # 诊断累积器
    pitch_all, inten_all = [], []
    row_counts = np.zeros(H, dtype=np.int64)      # 每行有效像素累计（诊断3）
    dropped_fov = 0                                # 视场外丢弃点数（诊断4）
    total_pts = 0
    edge_rows_hit = np.zeros(2, dtype=np.int64)    # 顶行/底行命中次数（诊断5：边缘堆积）
    frames = []
    for r_, _, fs in os.walk(ds_dir):
        frames += [os.path.join(r_, f) for f in fs if f.endswith(".bin")]
    t0 = time.time()
    for path in tqdm(sorted(frames), desc=group):
        d = load_frame(path, cfg)
        pc, ring, pitch = d["pc"], d["ring"], d["pitch_deg"]
        row, valid = _row_index(pitch, ring, cfg, H)
        total_pts += len(pc)
        dropped_fov += int((~valid).sum())
        # 诊断采样：每帧最多取 5000 点算分位数，避免内存爆炸
        if len(pitch) > 5000:
            sel = np.linspace(0, len(pitch) - 1, 5000).astype(int)
            pitch_all.append(pitch[sel]); inten_all.append(pc[sel, 3])
        else:
            pitch_all.append(pitch); inten_all.append(pc[:, 3])
        # 每行有效像素（诊断3）：用受 valid 约束的行号统计
        rv = row[valid]
        if len(rv):
            np.add.at(row_counts, rv, 1)
            edge_rows_hit[0] += int((rv == 0).sum())
            edge_rows_hit[1] += int((rv == H - 1).sum())
        if check_only:
            n += 1
            continue
        if DEVICE.type == "cuda":
            pc_t = torch.as_tensor(pc, device=DEVICE, dtype=torch.float32)
            row_t = torch.as_tensor(row, device=DEVICE)
            valid_t = torch.as_tensor(valid, device=DEVICE)
            lab_t = torch.as_tensor(d["label"], device=DEVICE) if d["label"] is not None else None
            snw_t = torch.as_tensor(d["snow"], device=DEVICE) if d["snow"] is not None else None
            rng_, it_, lab_, snw_, mask = project_gpu(pc_t, lab_t, snw_t, row_t, valid_t, H, W)
            rng_, it_, lab_, snw_, mask = [x.cpu().numpy() for x in (rng_, it_, lab_, snw_, mask)]
        else:
            rng_, it_, lab_, snw_, mask = project_cpu(pc, d["label"], d["snow"], row, valid, H, W)
        ratios.append(mask.mean())
        name = os.path.splitext(os.path.basename(path))[0]
        np.savez_compressed(os.path.join(out_dir, name + ".npz"),
                            range=rng_, intensity=it_, label=lab_, snow=snw_, mask=mask)
        n += 1

    pitch_arr = np.concatenate(pitch_all) if pitch_all else np.array([0.0])
    inten_arr = np.concatenate(inten_all) if inten_all else np.array([0.0])
    q = [0, 1, 50, 99, 100]
    diag = {
        "group": group, "dataset": ds_name, "frames": n,
        "pitch_quantiles": {str(p): round(float(v), 2) for p, v in zip(q, np.percentile(pitch_arr, q))},
        "intensity_quantiles": {str(p): round(float(v), 3) for p, v in zip(q, np.percentile(inten_arr, q))},
        "row_count_min": int(row_counts.min()), "row_count_max": int(row_counts.max()),
        "dropped_out_of_fov": dropped_fov,
        "dropped_ratio": round(dropped_fov / max(total_pts, 1), 5),
        "edge_row_hits": {"row0": int(edge_rows_hit[0]), "row_last": int(edge_rows_hit[1])},
    }
    avg = float(np.mean(ratios)) if ratios else 0.0
    dt = time.time() - t0
    print(f"[{group}] 帧={n} 有效占比={avg:.1%} 用时={dt:.1f}s | "
          f"俯角[{diag['pitch_quantiles']['0']},{diag['pitch_quantiles']['100']}]° "
          f"强度max={diag['intensity_quantiles']['100']} 视场外丢弃={dropped_fov}({diag['dropped_ratio']:.2%}) "
          f"边缘命中row0/row63={edge_rows_hit[0]}/{edge_rows_hit[1]}")
    return n, avg, diag


def main():
    ap = argparse.ArgumentParser(description="点云投影（按传感器独立配置）")
    ap.add_argument("--check", action="store_true", help="只跑诊断不写 npz")
    ap.add_argument("--datasets", default="", help="只处理指定组，逗号分隔（默认全部）")
    args = ap.parse_args()

    cfg_all = CL.datasets()
    # 组 → (数据目录, 数据集名, 数据集配置)
    groups = []
    for weather in ["dense_fog", "light_fog", "rain", "snow"]:
        groups.append((weather, os.path.join(DATA, "SemanticSTF", weather), "SemanticSTF"))
    wads = os.path.join(DATA, "WADS")
    if os.path.isdir(wads):
        for seq in sorted(os.listdir(wads)):
            sd = os.path.join(wads, seq)
            if os.path.isdir(sd):
                groups.append((f"wads_{seq}", sd, "WADS"))
    kroot = os.path.join(DATA, "SemanticKITTI", "sequences")
    if os.path.isdir(kroot):
        for seq in sorted(os.listdir(kroot)):
            sd = os.path.join(kroot, seq)
            if os.path.isdir(sd):
                groups.append((f"kitti_{seq}", sd, "SemanticKITTI"))

    want = set(g.strip() for g in args.datasets.split(",") if g.strip())
    report, diags = [], []
    for group, ds_dir, ds_name in groups:
        if want and group not in want:
            continue
        cfg = cfg_all["sensors"][ds_name]
        n, avg, diag = run(ds_dir, group, ds_name, cfg, check_only=args.check)
        report.append([ds_name, group, n, f"{avg:.1%}" if not args.check else "check-only", diag["dropped_ratio"]])
        diags.append(diag)

    # 诊断 CSV + 投影配置签名
    diag_csv = os.path.join(ROOT, "02_processed", "projection_diagnostics.csv")
    with open(diag_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["组", "数据集", "帧数", "有效占比", "视场外丢弃比例", "俯角分位0/50/100",
                    "强度分位0/50/100", "视场外丢弃点数", "边缘命中row0/row63"])
        for d in diags:
            w.writerow([d["group"], d["dataset"], d["frames"],
                        d["pitch_quantiles"], d["intensity_quantiles"],
                        d["dropped_out_of_fov"], d["edge_row_hits"]])
    sig_path = os.path.join(ROOT, "02_processed", "projection_signature.json")
    with open(sig_path, "w", encoding="utf-8") as f:
        json.dump({"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                   "check_only": args.check,
                   "configs_sha256": {n: CL.sha256_file(os.path.join(CL.CFG_DIR, n + ".yaml"))
                                      for n in ("datasets", "evaluation")},
                   "code_sha256": CL.sha256_file(os.path.abspath(__file__)),
                   "diagnostics": diags}, f, indent=2, ensure_ascii=False)
    print(f"\n诊断 → {diag_csv}\n投影签名 → {sig_path}")
    if args.check:
        print("\n[--check] 未写任何 npz。确认分位数/丢弃比例合理后再去掉 --check 正式重投影。")
    else:
        print(f"\n全部完成！共投影 {sum(r[2] for r in report)} 帧 → {OUT}")


if __name__ == "__main__":
    main()
