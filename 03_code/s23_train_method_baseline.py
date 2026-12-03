# -*- coding: utf-8 -*-
"""s23 已发表架构对照：SalsaNext 式 range-view 分割网络（玻尔 P1-4 真正的方法对照）。

【为什么需要这个脚本】
s17 的 HEAVY/CAP10x 只是"把参数放大10倍"的容量对照，回答"容量有没有收益"；
它【不是】已发表方法，不能回答"已有更强方法在本协议下表现如何"。
本脚本实现一个 SalsaNext/CENet 风格的已发表架构（纯 PyTorch，无自定义算子），
在【完全相同】的协议下训练评估：同数据划分、同训练预算、同标签口径、同评估脚本。

【与 s17 的分工】
  - CAP10x（s17）→ 问题1：容量增加有无收益
  - SALSA（本脚本）→ 问题2：已发表更强架构在该协议下表现如何
两者都填进论文表2/表10的对照讨论，但定位不同，不可混为一谈。

【网络】SalsaNext 核心思想：
  - 残差瓶颈块（Residual Block）+ 膨胀卷积上下文模块（Dilated Context Module, dilations 1,2,4,8,16）
  - 编码器-解码器 + 跳跃连接；最后一层像素级分类头
  - 参数量约 0.5M（介于本文 0.118M 与 CAP10x 1.155M 之间）

用法：
  python s23_train_method_baseline.py --all        # 三种子训练
  python s23_train_method_baseline.py              # 跑下一个种子（增量）
输出：04_runs/SALSA_s{seed}/ 下 config.yaml + log.csv + best.pth
评估：训练后用 s15_full_matrix_eval.py 的 HEAVY 评估通道（把 exp_id=SALSA 加入配置），
      或直接复用 s08_eval.py --exp_id SALSA --seed X --test_weather W。
"""
import os
import sys
import csv
import json
import time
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
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "04_runs")
PROG = os.path.join(HERE, ".progress_s23.json")
sys.path.insert(0, HERE)
import config_loader as CL
from s07_train_joint import RangeViewDataset, NUM_CLASSES, miou, count_params, miou_components, global_miou

cfg = CL.train()["train"]
SEEDS = tuple(cfg["seeds"])
EPOCHS = int(cfg["epochs"])
PATIENCE = int(cfg["patience"])
LR = float(cfg["lr"])
BATCH = 8           # 与 s17 容量对照保持一致以公平对比
NW = 4
WIDTH = 20          # 实测 0.475M 参数，介于 LiteUNet(0.118M) 与 CAP10x(1.155M) 之间


def conv_bn_relu(in_c, out_c, k=3, stride=1, pad=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, k, stride, pad, dilation=dilation, bias=False),
        nn.BatchNorm2d(out_c), nn.ReLU(inplace=True))


class ResidualBlock(nn.Module):
    """SalsaNext 残差块：主路径两层卷积 + 恒等捷径。"""
    def __init__(self, ch):
        super().__init__()
        self.body = nn.Sequential(conv_bn_relu(ch, ch), nn.Conv2d(ch, ch, 3, 1, 1, bias=False), nn.BatchNorm2d(ch))
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.body(x) + x)


class DilatedContext(nn.Module):
    """膨胀上下文模块：并行多尺度膨胀，聚合大感受野（SalsaNext 核心）。"""
    def __init__(self, ch, dilations=(1, 2, 4, 8, 16)):
        super().__init__()
        self.branches = nn.ModuleList([conv_bn_relu(ch, ch // 4, 3, 1, d, d) for d in dilations])
        self.fuse = conv_bn_relu((ch // 4) * len(dilations), ch, 1, 1, 0)

    def forward(self, x):
        return self.fuse(torch.cat([b(x) for b in self.branches], 1))


class SalsaNextLite(nn.Module):
    def __init__(self, in_ch=2, n_classes=NUM_CLASSES, width=WIDTH):
        super().__init__()
        self.stem = conv_bn_relu(in_ch, width)
        self.e1 = nn.Sequential(ResidualBlock(width), ResidualBlock(width))
        self.e2 = nn.Sequential(conv_bn_relu(width, width * 2, stride=2),
                                ResidualBlock(width * 2), ResidualBlock(width * 2))
        self.e3 = nn.Sequential(conv_bn_relu(width * 2, width * 4, stride=2),
                                ResidualBlock(width * 4), ResidualBlock(width * 4))
        self.ctx = DilatedContext(width * 4)
        self.d2 = conv_bn_relu(width * 4 + width * 2, width * 2)
        self.d1 = conv_bn_relu(width * 2 + width, width)
        self.head = nn.Conv2d(width, n_classes, 1)
        self.drop = nn.Dropout2d(0.1)

    def forward(self, x):
        f0 = self.stem(x)
        f1 = self.e1(f0)
        f2 = self.e2(f1)
        f3 = self.e3(f2)
        f3 = self.ctx(f3)
        d2 = self.d2(torch.cat([F.interpolate(f3, size=f2.shape[2:], mode="bilinear", align_corners=False), f2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, size=f1.shape[2:], mode="bilinear", align_corners=False), f1], 1))
        return self.head(self.drop(d1)), None


def train_salsa(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = os.path.join(RUNS, f"SALSA_s{seed}")
    os.makedirs(run_dir, exist_ok=True)

    ds = RangeViewDataset("dense_fog", "train")
    val = RangeViewDataset("dense_fog", "val")
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=NW, drop_last=True,
                    pin_memory=True, persistent_workers=(NW > 0))
    vl = DataLoader(val, batch_size=BATCH, shuffle=False, num_workers=NW,
                    pin_memory=True, persistent_workers=(NW > 0))
    model = SalsaNextLite().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler()
    cls_w = torch.ones(NUM_CLASSES, device=dev); cls_w[0] = 0.0

    cfg = dict(exp_id="SALSA", seed=seed, train_weather="dense_fog", epochs=EPOCHS,
               lr=LR, batch=BATCH, width=WIDTH, params_M=round(count_params(model), 3),
               network="SalsaNextLite(residual+dilated-context)",
               role="已发表架构同协议对照（SalsaNext/CENet式）")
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
                loss = (F.cross_entropy(seg, y, weight=cls_w, reduction="none") * vf).sum() / vf.sum().clamp(min=1.0)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item()
        sched.step(); model.eval()
        tot_inter = np.zeros(NUM_CLASSES, dtype=np.float64)
        tot_union = np.zeros(NUM_CLASSES, dtype=np.float64)
        with torch.no_grad():
            for x, y, noise, m in vl:
                seg, _ = model(x.to(dev))
                pi, pu = miou_components(seg.argmax(1).cpu(), y, m.cpu())
                tot_inter += pi; tot_union += pu
        vm = global_miou(tot_inter, tot_union); mins = (time.time() - t0) / 60
        open(log_path, "a").write(f"{ep},{tot/max(len(dl),1):.4f},{vm:.4f},{mins:.1f}\n")
        print(f"[SALSA_s{seed}] ep{ep} loss={tot/max(len(dl),1):.3f} val_mIoU={vm:.4f} ({mins:.0f}min)")
        if vm > best:
            best, bad = vm, 0
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pth"))
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"早停 ep{ep}"); break
    CL.save_run_signature(run_dir, extra={"exp_id": "SALSA", "seed": seed})
    return best


def load_progress():
    return json.load(open(PROG)).get("next", 0) if os.path.exists(PROG) else 0


def main():
    os.chdir(HERE)
    if "--all" in sys.argv[1:]:
        for i in range(load_progress(), len(SEEDS)):
            print(f"\n==== s23 方法对照 {i+1}/{len(SEEDS)}: SALSA_s{SEEDS[i]} ====")
            train_salsa(SEEDS[i]); json.dump({"next": i + 1}, open(PROG, "w"))
        return
    nxt = load_progress()
    if nxt >= len(SEEDS):
        print("s23 队列已完成"); return
    print(f"\n==== s23 方法对照 {nxt+1}/{len(SEEDS)}: SALSA_s{SEEDS[nxt]} ====")
    train_salsa(SEEDS[nxt]); json.dump({"next": nxt + 1}, open(PROG, "w"))


if __name__ == "__main__":
    main()
