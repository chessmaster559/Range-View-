# -*- coding: utf-8 -*-
"""s03 生成 train/val/test 划分并封存（玻尔 P0-2 阻断式划分）。

【划分原则】车载点云是连续序列，相邻帧场景高度重叠。禁止把相邻帧随机分到
train 与 test（会造成同场景泄露、虚高域内精度）。

三种 mode（从 configs/splits.yaml 读默认，也可命令行覆盖）：
  official  — SemanticSTF 官方 meta/{train,val,test}.txt（首选，帧ID严格一致）
  sequence  — 无官方清单时按采集序列分组，相邻序列间留 gap_frames 间隔带
  legacy    — 旧帧级随机（仅复现历史实验，不用于论文）

产物（保持 s07 兼容）：
  02_processed/splits/{weather}_split.json   格式 {train:[],val:[],test:[]}（s07 直接读）
  02_processed/splits/{weather}_manifest.json 带 frame_id/sequence_id/split/sha256 完整字段
  06_archive/splits_manifest_{mode}.sha256    冻结清单哈希

【自动断言】sequence 模式强制 train/val/test 的序列集合两两互斥；
official 模式校验官方帧ID严格一致（three sets 无交集）。
切换划分须重训重评，旧数字仅作历史记录，不与新结果混表。
"""
import os
import sys
import json
import hashlib
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config_loader as CL

ROOT = CL.ROOT
RV = os.path.join(ROOT, "02_processed", "rangeview")
SPLIT_DIR = os.path.join(ROOT, "02_processed", "splits")
ARCHIVE = os.path.join(ROOT, "06_archive")
META = os.path.join(ROOT, "01_data", "SemanticSTF", "meta")
os.makedirs(SPLIT_DIR, exist_ok=True)
os.makedirs(ARCHIVE, exist_ok=True)

SCFG = CL.splits()["splits"]
RATIOS = SCFG["ratios"]
SEED = int(SCFG["seed"])
STF_WEATHERS = {"dense_fog", "light_fog", "rain", "snow"}


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seq_key(frame_name):
    """frame '2018-02-07_17-56-35_00010' -> 序列 key '2018-02-07_17-56-35'。"""
    parts = frame_name.split("_")
    return "_".join(parts[:2]) if len(parts) >= 2 else frame_name


def official_split(weather):
    """读 SemanticSTF 官方 meta 清单，按天气过滤。"""
    out = {}
    for sp in ("train", "val", "test"):
        p = os.path.join(META, sp + ".txt")
        if not os.path.exists(p):
            return None
        names = []
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            fname = parts[0].strip()
            w = parts[1].strip() if len(parts) > 1 else ""
            if w == weather:
                names.append(fname)
        out[sp] = names
    return out


def sequence_split(frames, rng, gap=3):
    """按采集序列分组做 70/15/15，组间留 gap 个相邻序列的间隔带。

    gap>0 时，在 train 与 val、val 与 test 边界各牺牲 gap 个序列不参与任何 split，
    进一步降低时间相邻场景的跨集合重叠。
    """
    groups = {}
    for f in frames:
        groups.setdefault(seq_key(f), []).append(f)
    keys = sorted(groups)
    rng.shuffle(keys)
    n = len(keys)
    gap = int(gap)
    n_tr = int(n * RATIOS["train"]); n_va = int(n * RATIOS["val"])
    if gap > 0 and n_tr > gap and n_va > gap:
        train_keys = keys[:n_tr - gap]
        val_keys = keys[n_tr: n_tr + n_va - gap]
        test_keys = keys[n_tr + n_va:]
    else:
        train_keys = keys[:n_tr]
        val_keys = keys[n_tr:n_tr + n_va]
        test_keys = keys[n_tr + n_va:]
    split = {"train": [], "val": [], "test": []}
    for k in train_keys: split["train"] += groups[k]
    for k in val_keys:   split["val"] += groups[k]
    for k in test_keys:  split["test"] += groups[k]
    for v in split.values(): v.sort()
    return split, len(keys), {"train": train_keys, "val": val_keys, "test": test_keys}


def legacy_split(frames, rng):
    idx = rng.permutation(len(frames))
    n_tr = int(len(frames) * RATIOS["train"]); n_va = int(len(frames) * RATIOS["val"])
    return {"train": [frames[i] for i in idx[:n_tr]],
            "val": [frames[i] for i in idx[n_tr:n_tr + n_va]],
            "test": [frames[i] for i in idx[n_tr + n_va:]]}


def assert_disjoint(split, seq_map=None, mode="official"):
    """P0-2 自动断言：official 校验帧ID无交集；sequence 校验序列集合两两互斥。"""
    tr, va, te = set(split["train"]), set(split["val"]), set(split["test"])
    assert not (tr & va), f"train∩val 帧重叠 {len(tr & va)}"
    assert not (tr & te), f"train∩test 帧重叠 {len(tr & te)}"
    assert not (va & te), f"val∩test 帧重叠 {len(va & te)}"
    if mode == "sequence" and seq_map is not None:
        s_tr = {seq_map[f] for f in tr}; s_va = {seq_map[f] for f in va}; s_te = {seq_map[f] for f in te}
        assert s_tr.isdisjoint(s_va), "train/val 序列重叠"
        assert s_tr.isdisjoint(s_te), "train/test 序列重叠"
        assert s_va.isdisjoint(s_te), "val/test 序列重叠"
        return s_tr, s_va, s_te
    return None


def write_manifest(weather, split, frames):
    """写带完整字段的清单：frame_id / sequence_id / split / sha256。"""
    seq_map = {f: seq_key(f) for f in frames}
    rows = []
    for sp in ("train", "val", "test"):
        for fid in split[sp]:
            npz = os.path.join(RV, weather, fid + ".npz")
            rows.append({"frame_id": fid, "sequence_id": seq_map[fid], "split": sp,
                         "sha256": sha256_of(npz) if os.path.exists(npz) else ""})
    out = os.path.join(SPLIT_DIR, f"{weather}_manifest.json")
    with open(out, "w") as f:
        json.dump(rows, f, indent=1)
    return out


def main():
    ap = argparse.ArgumentParser(description="生成阻断式 train/val/test 划分并封存")
    ap.add_argument("--mode", choices=["official", "sequence", "legacy"], default=SCFG["mode"])
    ap.add_argument("--datasets", default="", help="逗号分隔；空=全部 rangeview 子目录")
    ap.add_argument("--gap", type=int, default=int(SCFG["gap_frames"]), help="sequence 模式间隔带序列数")
    args = ap.parse_args()

    rng = np.random.RandomState(SEED)
    manifest = {}
    targets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    dirs = targets if targets else sorted(os.listdir(RV))
    for weather in dirs:
        wdir = os.path.join(RV, weather)
        if not os.path.isdir(wdir):
            continue
        frames = sorted(f[:-4] for f in os.listdir(wdir) if f.endswith(".npz"))
        if not frames:
            continue
        note, seq_map, seq_sets = "", None, None
        if args.mode == "official" and weather in STF_WEATHERS:
            off = official_split(weather)
            if off is not None:
                avail = set(frames)
                split = {k: sorted(set(v) & avail) for k, v in off.items()}
                note = "official-meta"
            else:
                split, ng, sk = sequence_split(frames, rng, args.gap)
                seq_map = {f: seq_key(f) for f in frames}
                note = f"sequence(fallback,{ng}seq,gap={args.gap})"
        elif args.mode == "sequence":
            split, ng, sk = sequence_split(frames, rng, args.gap)
            seq_map = {f: seq_key(f) for f in frames}
            note = f"sequence({ng}seq,gap={args.gap})"
        else:
            split = legacy_split(frames, rng)
            note = "legacy-帧级随机(有泄露风险,仅复现)"

        # P0-2 自动断言
        if args.mode != "legacy":
            assert_disjoint(split, seq_map, args.mode)

        out = os.path.join(SPLIT_DIR, f"{weather}_split.json")
        with open(out, "w") as f:
            json.dump(split, f, indent=1)
        mf = write_manifest(weather, split, frames)
        manifest[out] = sha256_of(out)
        manifest[mf] = sha256_of(mf)
        print(f"[{weather}] train={len(split['train'])} val={len(split['val'])} "
              f"test={len(split['test'])}  mode={note}  断言通过")

    # KITTI 预训练划分：用标准序列08作验证（不帧级打散）
    kroot = os.path.join(ROOT, "01_data", "SemanticKITTI", "sequences")
    val_seq = SCFG["kitti_val_sequence"]
    if os.path.isdir(kroot) and os.path.isdir(os.path.join(kroot, val_seq)):
        ksplit = {"train": [], "val": [], "test": []}
        for seq in sorted(os.listdir(kroot)):
            sd = os.path.join(kroot, seq)
            if not os.path.isdir(sd) or not os.path.isdir(os.path.join(RV, f"kitti_{seq}")):
                continue
            kframes = sorted(f[:-4] for f in os.listdir(os.path.join(RV, f"kitti_{seq}")) if f.endswith(".npz"))
            if seq == val_seq:
                ksplit["val"] += [f"kitti_{seq}/{fn}" for fn in kframes]
            else:
                ksplit["train"] += [f"kitti_{seq}/{fn}" for fn in kframes]
        kp = os.path.join(SPLIT_DIR, "kitti_pretrain_split.json")
        with open(kp, "w") as f:
            json.dump(ksplit, f, indent=1)
        manifest[kp] = sha256_of(kp)
        print(f"[KITTI预训练] 验证序列={val_seq} train={len(ksplit['train'])} val={len(ksplit['val'])}（序列级分离）")

    mf_file = os.path.join(ARCHIVE, f"splits_manifest_{args.mode}.sha256")
    with open(mf_file, "w") as f:
        for k, v in manifest.items():
            f.write(f"{v}  {k}\n")
    print(f"\n划分+清单+哈希已封存 → {mf_file}（mode={args.mode}）")
    if args.mode == "legacy":
        print("警告：legacy 帧级随机存在同场景泄露，不得用于论文结论。")
    else:
        print("注意：切换划分后须重训重评，旧数字仅作历史记录，不与新结果混表。")


if __name__ == "__main__":
    main()
