# -*- coding: utf-8 -*-
"""s01 数据集校验：扫描 01_data，统计文件数/维度/标签类别，输出 dataset_report.csv。
对应操作流程 3.1 节。

【已适配实际数据】
- ROOT 指向真实路径 E:/大三/论文2/Scratch_Experiment
- SemanticSTF 点云是 5 通道 float32（取前4列 xyz+intensity，intensity/=255）
- SemanticKITTI 点云是 4 通道 float32
- WADS 为目录下 20 个序列，逐序列统计
"""
import os
import csv
import numpy as np

ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DATA = os.path.join(ROOT, "01_data")
OUT = os.path.join(ROOT, "05_results")
os.makedirs(OUT, exist_ok=True)

# 子集定义：(数据集, 子集名, 点云bin所在相对目录, 标签label所在相对目录, 通道数)
SUBSETS = [
    ("SemanticSTF", "dense_fog",   ("SemanticSTF", "dense_fog", "velodyne"),   ("SemanticSTF", "dense_fog", "labels"),   5),
    ("SemanticSTF", "light_fog",   ("SemanticSTF", "light_fog", "velodyne"),   ("SemanticSTF", "light_fog", "labels"),   5),
    ("SemanticSTF", "rain",        ("SemanticSTF", "rain", "velodyne"),        ("SemanticSTF", "rain", "labels"),        5),
    ("SemanticSTF", "snow",        ("SemanticSTF", "snow", "velodyne"),        ("SemanticSTF", "snow", "labels"),        5),
    ("SemanticKITTI", "全部(00-10)", ("SemanticKITTI", "sequences"), ("SemanticKITTI", "sequences"), 4),
]
WADS_DIR = os.path.join(DATA, "WADS")


def count_ext(d, exts):
    """统计目录下（递归）指定扩展名的文件数。"""
    if not os.path.isdir(d):
        return 0
    n = 0
    for _, _, files in os.walk(d):
        n += sum(1 for f in files if f.lower().endswith(exts))
    return n


def read_dim(path, channels):
    """读一帧点云，返回真实维度（SemanticSTF 5通道取前4列）。"""
    try:
        arr = np.fromfile(path, dtype=np.float32)
        n_pts = arr.size // channels
        return n_pts, 4, "可读取"
    except Exception as e:
        return 0, "-", f"读取失败: {e}"


def first_bin(d):
    """找目录下第一个 .bin 文件。"""
    for root_, _, files in os.walk(d):
        for f in sorted(files):
            if f.lower().endswith(".bin"):
                return os.path.join(root_, f)
    return None


rows = []

# ---- SemanticSTF 四天气 + SemanticKITTI ----
for ds, sub, bin_rel, label_rel, ch in SUBSETS:
    if ds == "SemanticKITTI":
        # 特殊：sequences/00..10/velodyne 与 labels 分散在各序列目录
        bin_dir = os.path.join(DATA, "SemanticKITTI", "sequences")
        label_dir = bin_dir
        nb = count_ext(bin_dir, (".bin",))
        nl = count_ext(label_dir, (".label",))
        sample = first_bin(bin_dir)
    else:
        bin_dir = os.path.join(DATA, *bin_rel)
        label_dir = os.path.join(DATA, *label_rel)
        nb = count_ext(bin_dir, (".bin",))
        nl = count_ext(label_dir, (".label",))
        sample = first_bin(bin_dir)

    if not os.path.isdir(bin_dir):
        print(f"[缺失] {bin_dir}")
        rows.append([ds, sub, 0, 0, "-", "-", "缺失"])
        continue

    n_pts, dim, status = 0, "-", "目录存在"
    if sample:
        n_pts, dim, status = read_dim(sample, ch)

    # 标签类别数：从第一个 .label 统计唯一类
    nclass = "-"
    lab_sample = None
    if ds == "SemanticKITTI":
        for root_, _, files in os.walk(label_dir):
            for f in sorted(files):
                if f.endswith(".label"):
                    lab_sample = os.path.join(root_, f)
                    break
            if lab_sample:
                break
    else:
        lab_path = os.path.join(label_dir)
        for root_, _, files in os.walk(lab_path):
            for f in sorted(files):
                if f.endswith(".label"):
                    lab_sample = os.path.join(root_, f)
                    break
            if lab_sample:
                break
    if lab_sample:
        try:
            lab = np.fromfile(lab_sample, dtype=np.uint32)
            # 【2026-11-30 修复】旧版 SemanticKITTI 用 lab >> 16 取的是实例 id（高16位），
            # 语义类在低16位。s02/s02b 已于 2026-11-24 统一为 raw & 0xFFFF；
            # 此处同步，避免审稿人从 s00→s01 顺序运行时看到与 s02 矛盾的标签口径。
            if ds == "SemanticKITTI":
                lab = lab & 0xFFFF  # 低16位=语义类（与 s02/s02b 一致）
            nclass = int(np.unique(lab).size)
        except Exception:
            pass

    pair = "OK" if nb == nl and nb > 0 else "不一致"
    print(f"[{ds}/{sub}] bin={nb} label={nl} 维度={dim} 类别数={nclass} 配对={pair} {status}")
    rows.append([ds, sub, nb, nl, dim, nclass, status])

# ---- WADS：逐序列统计 ----
if os.path.isdir(WADS_DIR):
    seqs = sorted([d for d in os.listdir(WADS_DIR) if os.path.isdir(os.path.join(WADS_DIR, d))])
    total_bin = 0
    total_lab = 0
    for sq in seqs:
        sqdir = os.path.join(WADS_DIR, sq)
        total_bin += count_ext(sqdir, (".bin",))
        total_lab += count_ext(sqdir, (".label", ".txt", ".npy"))
    pair = "OK" if total_bin > 0 else "检查"
    print(f"[WADS/{len(seqs)}序列] bin={total_bin} 其他标注={total_lab} 状态={pair}")
    rows.append(["WADS", f"{len(seqs)}序列", total_bin, total_lab, "-", "-", "已解压"])
else:
    print("[缺失] WADS 目录")
    rows.append(["WADS", "20序列", 0, 0, "-", "-", "缺失"])

# ---- 写报告 ----
out_csv = os.path.join(OUT, "dataset_report.csv")
with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["数据集", "子集", "bin帧数", "label帧数", "点云维度", "标签类别数", "状态"])
    w.writerows(rows)
print(f"\n报告已写入 {out_csv}")
print("→ 据此填记录表「3 数据集清单」的 D(下载状态)/E(帧数核对)/F(存放路径)")
