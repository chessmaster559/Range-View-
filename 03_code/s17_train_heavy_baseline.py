# -*- coding: utf-8 -*-
"""s17 十倍容量对照训练（CAP10x；玻尔 P1-4 正名）。

【定位正名 2026-11-30】本配置【不是】已发表的强方法复现，【不得】包装成
"SOTA 基线"或"重型强基线"。它回答的唯一问题是：把参数量放大约 10 倍，
在完全同协议下是否有精度收益 —— 即"容量对照（capacity control, CAP10x）"。
真正的方法对照（已发表 range-view 架构 SalsaNext 式）见 s23_train_method_baseline.py。
exp_id 保留 "HEAVY" 仅为兼容已有 04_runs / 评估表 / 逐帧文件 / 论文表格的数据链，
不作方法学宣称；论文正文与图表须表述为"十倍容量对照 CAP10x"。

网络：HeavyRangeNet —— 深度可分离 U-Net + 瓶颈处膨胀卷积（dilation 2/4/8），
    无自定义 CUDA 算子，Windows 可直接跑。width=48 实测 1.155M 参数，
    相对本文 LiteUNet 0.118M 约重 10 倍。

用法：python s17_train_heavy_baseline.py --all（三种子） 或绿色按钮逐任务。
输出：04_runs/HEAVY_s{seed}/ 下 config.yaml + log.csv + best.pth。
"""
import os
import sys
import csv
import json
import time
import shutil
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RUNS = os.path.join(ROOT, "04_runs")
PROG = os.path.join(HERE, ".progress_s17.json")
sys.path.insert(0, HERE)
from s07_train_joint import (RangeViewDataset, NUM_CLASSES, miou, count_params,
                             miou_components, global_miou, DSConv)

SEEDS = (42, 123, 2024)
EPOCHS = 50
LR = 1e-3          # 与第一轮 B 系列同口径（从零训练，非预训练微调）
BATCH = 8          # 模型更大，batch 相应调小以适配 8GB 显存
PATIENCE = 10
NW = 4
WIDTH = 48         # 基础宽度，实测 1.155M 参数（旧注释"2.5M"已修正）


class DilatedBlock(nn.Module):
    """瓶颈膨胀卷积块：并行多尺度 dilation，聚合更大感受野。"""

    def __init__(self, ch, dilations=(2, 4, 8)):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch, ch, 3, padding=d, dilation=d, groups=ch, bias=False),
                nn.Conv2d(ch, ch, 1, bias=False),
                nn.BatchNorm2d(ch),
                nn.ReLU(inplace=True),
            ) for d in dilations
        ])
        self.fuse = nn.Conv2d(ch * len(dilations), ch, 1, bias=False)

    def forward(self, x):
        outs = [conv(x) for conv in self.convs]
        return self.fuse(torch.cat(outs, dim=1))


class HeavyRangeNet(nn.Module):
    """膨胀卷积 range-view 分割网络（CENet/LENet 式，纯 PyTorch）。

    结构：DSConv U-Net 编码器 + 瓶颈膨胀块（dilation 2/4/8）+ 解码器。
    相对 LiteUNet（0.118M）"重一档"，作为同协议强基线。
    """

    def __init__(self, in_ch=2, n_classes=NUM_CLASSES, width=WIDTH):
        super().__init__()
        self.e1 = DSConv(in_ch, width)
        self.e2 = DSConv(width, width * 2, 2)
        self.e3 = DSConv(width * 2, width * 4, 2)
        self.e4 = DSConv(width * 4, width * 8, 2)
        self.dil = DilatedBlock(width * 8)  # 瓶颈膨胀，扩大感受野
        self.d3 = DSConv(width * 8 + width * 4, width * 4)
        self.d2 = DSConv(width * 4 + width * 2, width * 2)
        self.d1 = DSConv(width * 2 + width, width)
        self.seg_head = nn.Conv2d(width, n_classes, 1)

    def forward(self, x):
        f1 = self.e1(x)
        f2 = self.e2(f1)
        f3 = self.e3(f2)
        f4 = self.e4(f3)
        f4 = self.dil(f4)
        d3 = self.d3(torch.cat([F.interpolate(f4, scale_factor=2, mode="nearest"), f3], 1))
        d2 = self.d2(torch.cat([F.interpolate(d3, scale_factor=2, mode="nearest"), f2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, scale_factor=2, mode="nearest"), f1], 1))
        return self.seg_head(d1), None  # 返回 (seg, None) 与 LiteUNet 接口对齐


def train_heavy(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = os.path.join(RUNS, f"HEAVY_s{seed}")
    if os.path.isdir(run_dir):
        shutil.rmtree(run_dir)
    os.makedirs(run_dir, exist_ok=True)

    ds = RangeViewDataset("dense_fog", "train")
    val = RangeViewDataset("dense_fog", "val")
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=NW,
                    drop_last=True, pin_memory=True, persistent_workers=(NW > 0))
    vl = DataLoader(val, batch_size=BATCH, shuffle=False, num_workers=NW,
                    pin_memory=True, persistent_workers=(NW > 0))

    model = HeavyRangeNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler()
    cls_w = torch.ones(NUM_CLASSES, device=dev)
    cls_w[0] = 0.0  # unlabeled 不计损失

    cfg = dict(exp_id="HEAVY", seed=seed, train_weather="dense_fog", epochs=EPOCHS,
               lr=LR, batch=BATCH, width=WIDTH, params_M=round(count_params(model), 3),
               network="HeavyRangeNet(dilated)",
               role="CAP10x 十倍容量对照（非已发表强方法；exp_id沿用HEAVY仅为数据兼容）")
    json.dump(cfg, open(os.path.join(run_dir, "config.yaml"), "w"), indent=1)

    log_path = os.path.join(run_dir, "log.csv")
    open(log_path, "w").write("epoch,train_loss,val_miou,minutes\n")
    best, bad, t0 = -1.0, 0, time.time()
    for ep in range(EPOCHS):
        model.train()
        tot = 0.0
        for x, y, noise, m in dl:
            x, y, m = x.to(dev), y.to(dev), m.to(dev)
            with torch.cuda.amp.autocast():
                valid = m.bool() & (y > 0)  # 统一口径：排除未标注类
                vf = valid.float()
                seg, _ = model(x)
                loss = (F.cross_entropy(seg, y, weight=cls_w, reduction="none") * vf).sum() / vf.sum().clamp(min=1.0)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
        sched.step()
        model.eval()
        tot_inter = np.zeros(NUM_CLASSES, dtype=np.float64)
        tot_union = np.zeros(NUM_CLASSES, dtype=np.float64)
        with torch.no_grad():
            for x, y, noise, m in vl:
                seg, _ = model(x.to(dev))
                pi, pu = miou_components(seg.argmax(1).cpu(), y, m.cpu())
                tot_inter += pi; tot_union += pu
        vm = global_miou(tot_inter, tot_union)
        mins = (time.time() - t0) / 60
        open(log_path, "a").write(f"{ep},{tot/max(len(dl),1):.4f},{vm:.4f},{mins:.1f}\n")
        print(f"[HEAVY_s{seed}] ep{ep} loss={tot/max(len(dl),1):.3f} val_mIoU={vm:.4f} ({mins:.0f}min)")
        if vm > best:
            best, bad = vm, 0
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pth"))
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"早停 ep{ep}")
                break
    # 2026-11-30 玻尔P0-1：生效配置+代码SHA随checkpoint保存
    try:
        import config_loader as _cl
        _cl.save_run_signature(run_dir, extra={"exp_id": "HEAVY/CAP10x", "seed": seed})
    except Exception as _e:
        print(f"  [warn] run_signature 保存失败: {_e}")
    return best


def load_progress():
    if os.path.exists(PROG):
        return json.load(open(PROG)).get("next", 0)
    return 0


def save_progress(n):
    json.dump({"next": n}, open(PROG, "w"))


def main():
    os.chdir(HERE)
    if "--all" in sys.argv[1:]:
        for i in range(load_progress(), len(SEEDS)):
            print(f"\n==== s17 重型基线 {i+1}/{len(SEEDS)}: HEAVY_s{SEEDS[i]} ====")
            train_heavy(SEEDS[i])
            save_progress(i + 1)
        return
    nxt = load_progress()
    if nxt >= len(SEEDS):
        print("s17 队列已完成"); return
    print(f"\n==== s17 重型基线 {nxt+1}/{len(SEEDS)}: HEAVY_s{SEEDS[nxt]} ====")
    train_heavy(SEEDS[nxt])
    save_progress(nxt + 1)


if __name__ == "__main__":
    main()
