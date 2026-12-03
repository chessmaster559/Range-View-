# -*- coding: utf-8 -*-
"""s13 KITTI range-view 预训练（第二轮基础，对应操作流程 4.1(1)）。

在全部 11 个 KITTI 序列上预训练 LiteUNet 分割头（仅语义分割，无副头），
50 epoch、lr=1e-3、AdamW+cosine、batch=16、AMP、三种子 42/123/2024。
输出：04_runs/pretrained_kitti_s{seed}/best.pth + config.yaml + log.csv
预训练权重供 s14 微调用（strict=False 加载 encoder+seg_head）。

前置条件：必须先跑 s02b_reproject_kitti.py 修复 KITTI 标签。
GPU 加速：batch=16 + num_workers=2 + AMP，0.118M 模型在 8GB 显存充裕。
用法：PyCharm 绿色按钮（队列模式）或 python s13_pretrain.py --all
"""
import os, sys, csv, json, time, shutil, subprocess
import numpy as np
import torch
from torch.utils.data import DataLoader, ConcatDataset

try: sys.stdout.reconfigure(encoding="utf-8")
except: pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RUNS = os.path.join(ROOT, "04_runs")
PROG = os.path.join(HERE, ".progress_s13.json")
sys.path.insert(0, HERE)
import s07_train_joint as s07
from s07_train_joint import LiteUNet, RangeViewDataset, NUM_CLASSES, miou, count_params

SEEDS = (42, 123, 2024)
EPOCHS = 50; LR = 1e-3; BATCH = 16; PATIENCE = 10

class _KittiSeqDataset(RangeViewDataset):
    """按显式文件列表构造的 KITTI 子序列（绕过帧级 split）。"""
    def __init__(self, seq, frame_names):
        super().__init__(f"kitti_{seq}", "train")   # 只借基类数据管线/label重映射
        keep = set(frame_names)
        self.files = [f for f in self.files if os.path.splitext(os.path.basename(f))[0] in keep]


def build_kitti_dataset(split):
    """KITTI 预训练划分（玻尔 P0-2：序列级分离，不用帧级随机）。

    优先读 configs/splits.yaml 指定的 kitti_val_sequence（默认08）作独立验证集，
    train=其余序列；这与 s03 写出的 kitti_pretrain_split.json 口径一致。
    若冻结清单不存在，回退到旧的逐序列 split（仅复现历史，标注警告）。
    """
    import config_loader as CL
    RV = os.path.join(ROOT, "02_processed", "rangeview")
    val_seq = CL.splits()["splits"]["kitti_val_sequence"]
    frozen = os.path.join(ROOT, "02_processed", "splits", "kitti_pretrain_split.json")
    if os.path.exists(frozen):
        sp = json.load(open(frozen))
        # 清单里是 'kitti_XX/frame' 形式，按序列分组
        byseq = {}
        for key in ("train", "val"):
            for item in sp.get(key, []):
                if "/" in item:
                    seq, fn = item.split("/", 1)
                    byseq.setdefault(seq, {}).setdefault(key, []).append(fn)
        parts = []
        for seq, d in sorted(byseq.items()):
            names = d.get(split, [])
            if names:
                parts.append(_KittiSeqDataset(seq.replace("kitti_", ""), names))
        if parts:
            mode = f"frozen-seq(验证序列{val_seq})"
            ds = ConcatDataset(parts)
            ds.split_mode = mode
            return ds
    # 回退（旧口径）
    parts = []
    for d in sorted(os.listdir(RV)):
        if not d.startswith("kitti_"): continue
        p = os.path.join(ROOT, "02_processed", "splits", f"{d}_split.json")
        if not os.path.exists(p): continue
        parts.append(RangeViewDataset(d, split))
    if parts:
        ds = ConcatDataset(parts)
        ds.split_mode = "legacy-帧级随机(建议重跑s03生成冻结清单)"
        return ds
    return None

def pretrain_one(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = os.path.join(RUNS, f"pretrained_kitti_s{seed}")
    if os.path.isdir(run_dir): shutil.rmtree(run_dir)
    os.makedirs(run_dir, exist_ok=True)
    ds = build_kitti_dataset("train")
    val = build_kitti_dataset("val")
    if ds is None or val is None:
        print("KITTI 数据缺失，先跑 s02b_reproject_kitti.py"); return False
    print(f"KITTI train={len(ds)} val={len(val)} 帧设备={dev}")
    # 【2026-11-30 提速】KITTI 1.6 万帧、单帧读取约 12ms，原 nw=2 供数不足使 GPU 空转；
    # 仅提升并行读盘进程数，不改 batch/lr/epochs，训练数学与结果数值完全不变。
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=8,
                    drop_last=True, pin_memory=True, persistent_workers=True)
    vl = DataLoader(val, batch_size=BATCH, shuffle=False, num_workers=8,
                    pin_memory=True, persistent_workers=True)
    model = LiteUNet(2, NUM_CLASSES, 32, use_denoise_head=False,
                     use_conf_weight=False, use_uncertainty_head=False).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler()
    cls_w = torch.ones(NUM_CLASSES, device=dev); cls_w[0] = 0.0
    cfg = dict(exp_id="pretrained_kitti", seed=seed, train_weather="kitti_all",
               epochs=EPOCHS, lr=LR, batch=BATCH, params_M=round(count_params(model),3))
    json.dump(cfg, open(os.path.join(run_dir, "config.yaml"), "w"), indent=1)
    log_path = os.path.join(run_dir, "log.csv")
    open(log_path, "w").write("epoch,train_loss,val_miou,minutes\n")
    best, bad, t0 = -1.0, 0, time.time()
    for ep in range(EPOCHS):
        model.train(); tot = 0.0
        for x, y, noise, m in dl:
            x, y, m = x.to(dev), y.to(dev), m.to(dev)
            with torch.cuda.amp.autocast():
                valid = m.bool() & (y > 0)  # 统一口径：排除未标注类
                vf = valid.float()
                seg, _ = model(x)
                loss = (torch.nn.functional.cross_entropy(seg, y, weight=cls_w,
                        reduction="none") * vf).sum() / vf.sum().clamp(min=1.0)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item()
        sched.step()
        model.eval()
        tot_inter = np.zeros(NUM_CLASSES, dtype=np.float64)
        tot_union = np.zeros(NUM_CLASSES, dtype=np.float64)
        with torch.no_grad():
            for x, y, noise, m in vl:
                seg, _ = model(x.to(dev))
                pi, pu = s07.miou_components(seg.argmax(1).cpu(), y, m.cpu())
                tot_inter += pi; tot_union += pu
        vm = s07.global_miou(tot_inter, tot_union); mins = (time.time()-t0)/60
        open(log_path, "a").write(f"{ep},{tot/max(len(dl),1):.4f},{vm:.4f},{mins:.1f}\n")
        print(f"[kitti_s{seed}] ep{ep} loss={tot/max(len(dl),1):.3f} val_mIoU={vm:.4f} ({mins:.0f}min)")
        if vm > best: best, bad = vm, 0; torch.save(model.state_dict(), os.path.join(run_dir, "best.pth"))
        else:
            bad += 1
            if bad >= PATIENCE: print(f"早停 ep{ep}"); break
    # 2026-11-30 玻尔P0-1：生效配置+代码SHA随checkpoint保存
    try:
        import config_loader as _cl
        _cl.save_run_signature(run_dir, extra={"exp_id": "pretrained_kitti", "seed": seed})
    except Exception as _e:
        print(f"  [warn] run_signature 保存失败: {_e}")
    return True

def load_progress():
    if os.path.exists(PROG): return json.load(open(PROG)).get("next", 0)
    return 0
def save_progress(n): json.dump({"next": n}, open(PROG, "w"))

def main():
    os.chdir(HERE)
    if "--all" in sys.argv[1:]:
        for i in range(load_progress(), len(SEEDS)):
            if not pretrain_one(SEEDS[i]): break
            save_progress(i+1)
        return
    nxt = load_progress()
    if nxt >= len(SEEDS): print("s13 队列已完成"); return
    pretrain_one(SEEDS[nxt]); save_progress(nxt+1)

if __name__ == "__main__": main()
