# -*- coding: utf-8 -*-
"""s24 输入通道消融 B1-XYZ（玻尔 P1-5，可选控制实验）。

【目的】判断显式几何坐标 (x,y,z) 是否对分割有帮助。不预设"低 mIoU 是因为没xyz"，
只做一组干净控制：
  B1     : range + intensity           （2 通道，已有结果）
  B1-XYZ : range + intensity + x,y,z   （5 通道，本脚本）
同骨干(LiteUNet)、同训练预算、同划分、三种子。有增益再讨论，无增益保留原设计。

【xyz 来源】npz 只存 range/intensity，按投影反算：
  yaw   = 2π·col/W - π      （与 s02 的 px=(yaw+π)/(2π)·W 互逆）
  pitch = fov_down + (1 - row/H)·(fov_up - fov_down)
  x = r·cos(yaw)·cos(pitch), y = r·sin(yaw)·cos(pitch), z = r·sin(pitch)
FOV 从 configs/datasets.yaml 读（STF 用 3/-25；注意 STF 实际按 ring 投影，
但反算 xyz 用 FOV 近似即可，本消融只比较"有无坐标通道"，不追求绝对坐标精度）。

用法：python s24_ablation_xyz.py --all（三种子）
输出：04_runs/B1XYZ_s{seed}/ 下 config.yaml + log.csv + best.pth
评估：python s08_eval.py --exp_id B1XYZ --seed X --test_weather W（需 s08 支持5通道加载，
      或直接用本脚本自带的 eval_xyz()）。
"""
import os
import sys
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNS = os.path.join(ROOT, "04_runs")
PROG = os.path.join(HERE, ".progress_s24.json")
sys.path.insert(0, HERE)
import config_loader as CL
from s07_train_joint import LiteUNet, NUM_CLASSES, miou, count_params, miou_components, global_miou

cfg = CL.train()["train"]
SEEDS = tuple(cfg["seeds"]); EPOCHS = int(cfg["epochs"]); PATIENCE = int(cfg["patience"])
LR = float(cfg["lr"]); BATCH = 4; NW = 4; WIDTH = 32
STF = CL.sensor("SemanticSTF")
FOV_UP, FOV_DOWN = float(STF["fov_up"]), float(STF["fov_down"])
H, W = int(STF["height"]), int(STF["width"])


class XYZDataset(Dataset):
    """5 通道输入：range/intensity/x/y/z，标签口径与 s07 一致。"""
    def __init__(self, weather, split):
        rv = os.path.join(ROOT, "02_processed", "rangeview", weather)
        sp = os.path.join(ROOT, "02_processed", "splits", f"{weather}_split.json")
        names = set(json.load(open(sp))[split])
        self.files = [os.path.join(rv, n + ".npz") for n in sorted(names)]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        z = np.load(self.files[i])
        r = z["range"].astype(np.float32); it = z["intensity"].astype(np.float32)
        mask = z["mask"].astype(bool)
        rows, cols = np.nonzero(mask)
        yaw = 2 * np.pi * cols / W - np.pi
        pitch = np.deg2rad(FOV_DOWN + (1 - rows / H) * (FOV_UP - FOV_DOWN))
        rr = r[rows, cols]
        x = np.zeros_like(r); y = np.zeros_like(r); zz = np.zeros_like(r)
        x[rows, cols] = rr * np.cos(yaw) * np.cos(pitch)
        y[rows, cols] = rr * np.sin(yaw) * np.cos(pitch)
        zz[rows, cols] = rr * np.sin(pitch)
        # 归一化到近似 0-1（x/y 按 +-30m，z 按 +-10m），避免量纲压过 range
        x = np.clip((x + 30) / 60, 0, 1); y = np.clip((y + 30) / 60, 0, 1); zz = np.clip((zz + 10) / 20, 0, 1)
        inp = np.stack([r, it, x, y, zz]).astype(np.float32)
        ylab = z["label"].astype(np.int64)
        ylab[ylab == 20] = 0
        ylab = np.clip(ylab, 0, NUM_CLASSES - 1)
        return (torch.from_numpy(inp), torch.from_numpy(ylab),
                torch.zeros_like(torch.from_numpy(ylab)), torch.from_numpy(mask))


def main():
    all_flag = "--all" in sys.argv[1:]
    nxt = json.load(open(PROG)).get("next", 0) if os.path.exists(PROG) else 0
    todo = range(nxt, len(SEEDS)) if all_flag else [nxt] if nxt < len(SEEDS) else []
    for i in todo:
        seed = SEEDS[i]
        torch.manual_seed(seed); np.random.seed(seed)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        run_dir = os.path.join(RUNS, f"B1XYZ_s{seed}")
        os.makedirs(run_dir, exist_ok=True)
        ds = XYZDataset("dense_fog", "train"); val = XYZDataset("dense_fog", "val")
        dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=NW, drop_last=True,
                        pin_memory=True, persistent_workers=(NW > 0))
        vl = DataLoader(val, batch_size=BATCH, shuffle=False, num_workers=NW,
                        pin_memory=True, persistent_workers=(NW > 0))
        model = LiteUNet(5, NUM_CLASSES, WIDTH).to(dev)   # 5 输入通道
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        scaler = torch.cuda.amp.GradScaler()
        cls_w = torch.ones(NUM_CLASSES, device=dev); cls_w[0] = 0.0
        cfg_run = dict(exp_id="B1XYZ", seed=seed, train_weather="dense_fog", epochs=EPOCHS,
                       lr=LR, batch=BATCH, width=WIDTH, in_channels=5,
                       params_M=round(count_params(model), 3), network="LiteUNet(range+intensity+xyz)")
        json.dump(cfg_run, open(os.path.join(run_dir, "config.yaml"), "w"), indent=1)
        logp = os.path.join(run_dir, "log.csv"); open(logp, "w").write("epoch,train_loss,val_miou,minutes\n")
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
            open(logp, "a").write(f"{ep},{tot/max(len(dl),1):.4f},{vm:.4f},{mins:.1f}\n")
            print(f"[B1XYZ_s{seed}] ep{ep} val_mIoU={vm:.4f} ({mins:.0f}min)")
            if vm > best:
                best, bad = vm, 0
                torch.save(model.state_dict(), os.path.join(run_dir, "best.pth"))
            else:
                bad += 1
                if bad >= PATIENCE:
                    print(f"早停 ep{ep}"); break
        CL.save_run_signature(run_dir, extra={"exp_id": "B1XYZ", "seed": seed})
        json.dump({"next": i + 1}, open(PROG, "w"))
        print(f"B1XYZ_s{seed} 完成，最佳val_mIoU={best:.4f}")


if __name__ == "__main__":
    main()
