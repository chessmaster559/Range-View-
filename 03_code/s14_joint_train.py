# -*- coding: utf-8 -*-
"""s14 第二轮统一口径训练（KITTI 预训练 + lr=1e-4，对应 4.1(2)(3)）。

【统一口径原则（2026-11-24 定）】leave-one-out 泛化矩阵的每一格都必须走同一训练协议
（KITTI 预训练 → STF/WADS 微调，lr=1e-4）。第一轮无预训练结果（B1/O1/A8/A3 及
B1snow/O1snow/A3snow、B1rain/O1rain/A3rain）全部降级为"预训练敏感性分析对照组"，
不被第二轮 leave-one-out 矩阵采用；第二轮预训练版单天气模型统一加 `pt` 后缀命名，
避免覆盖第一轮结果。

队列结构（全部 KITTI 预训练 + lr=1e-4）：
  joint        —— 四天气等权联合训练（主实验，O1joint/B1joint/A3joint × 3种子）
  single(4天气) —— leave-one-out 泛化矩阵的 4 个训练方向，每方向 4 配置 × 3 种子：
                  dense_fog → B1pt/O1pt/A8pt/A3pt（pt=pretrained，区分第一轮无预训练）
                  snow      → B1snowpt/O1snowpt/A8snowpt/A3snowpt
                  rain      → B1rainpt/O1rainpt/A8rainpt/A3rainpt
                  light_fog → B1lightfog/O1lightfog/A8lightfog/A3lightfog

GPU 加速：batch=32 + num_workers=4 + AMP + pin_memory。
用法：python s14_joint_train.py --all  或 PyCharm 绿色按钮逐任务
"""
import os, sys, csv, json, time, shutil
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset, Subset

try: sys.stdout.reconfigure(encoding="utf-8")
except: pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RUNS = os.path.join(ROOT, "04_runs")
PROG = os.path.join(HERE, ".progress_s14.json")
sys.path.insert(0, HERE)
import s07_train_joint as s07
from s07_train_joint import (LiteUNet, RangeViewDataset, NUM_CLASSES, miou,
                             miou_components, miou_components_gpu, global_miou, count_params)

SEEDS = (42, 123, 2024)
EPOCHS = 50; LR_FT = 1e-4; BATCH = 32; PATIENCE = 10
NW = 4  # DataLoader worker 数（CPU 数据加载并行度）
STF_WEATHERS = ["dense_fog", "snow", "rain", "light_fog"]

# 配置定义（与 s07 ABLATIONS 对齐）
O1_KW = dict(lambda1=0.5, use_denoise_head=False, use_uncertainty_head=True,
             use_conf_weight=True, use_pseudo=False, use_wads=True, wads_ratio=2.0/3.0)
A3_KW = dict(O1_KW, sim_aug=True)
A8_KW = dict(O1_KW, use_wads=False)  # A8 = O1 去掉 WADS 数据混合（第一轮定义）
B1_KW = dict(use_denoise_head=False, use_conf_weight=False, use_pseudo=False, use_wads=False)

# 队列：(run_name, mode, weather_list, kwargs)
# 命名规则：第二轮预训练版单天气模型加 `pt` 后缀（区分第一轮无预训练），
# joint 模式无冲突故不加后缀；light_fog 第一轮未训练故不加 pt（本身即第二轮新口径）。
JOBS = []
# joint 模式（主实验：四天气联合训练）
for seed in SEEDS:
    JOBS.append(("O1joint", "joint", STF_WEATHERS, O1_KW, seed))
for seed in SEEDS:
    JOBS.append(("B1joint", "joint", STF_WEATHERS, B1_KW, seed))
for seed in SEEDS:
    JOBS.append(("A3joint", "joint", STF_WEATHERS, A3_KW, seed))
# single 模式：leave-one-out 泛化矩阵的 4 个训练方向，统一预训练口径
# dense_fog 方向（第一轮无预训练版 B1/O1/A8/A3 已存在，第二轮预训练版加 pt 后缀）
for seed in SEEDS:
    JOBS.append(("B1pt", "single", ["dense_fog"], B1_KW, seed))
for seed in SEEDS:
    JOBS.append(("O1pt", "single", ["dense_fog"], O1_KW, seed))
for seed in SEEDS:
    JOBS.append(("A8pt", "single", ["dense_fog"], A8_KW, seed))
for seed in SEEDS:
    JOBS.append(("A3pt", "single", ["dense_fog"], A3_KW, seed))
# snow 方向（第一轮 B1snow/O1snow/A3snow 无预训练，第二轮加 pt）
for seed in SEEDS:
    JOBS.append(("B1snowpt", "single", ["snow"], B1_KW, seed))
for seed in SEEDS:
    JOBS.append(("O1snowpt", "single", ["snow"], O1_KW, seed))
for seed in SEEDS:
    JOBS.append(("A8snowpt", "single", ["snow"], A8_KW, seed))
for seed in SEEDS:
    JOBS.append(("A3snowpt", "single", ["snow"], A3_KW, seed))
# rain 方向（第一轮 B1rain/O1rain/A3rain 无预训练，第二轮加 pt）
for seed in SEEDS:
    JOBS.append(("B1rainpt", "single", ["rain"], B1_KW, seed))
for seed in SEEDS:
    JOBS.append(("O1rainpt", "single", ["rain"], O1_KW, seed))
for seed in SEEDS:
    JOBS.append(("A8rainpt", "single", ["rain"], A8_KW, seed))
for seed in SEEDS:
    JOBS.append(("A3rainpt", "single", ["rain"], A3_KW, seed))
# light_fog 方向（第一轮未训练，无冲突，不加 pt）
for seed in SEEDS:
    JOBS.append(("B1lightfog", "single", ["light_fog"], B1_KW, seed))
for seed in SEEDS:
    JOBS.append(("O1lightfog", "single", ["light_fog"], O1_KW, seed))
for seed in SEEDS:
    JOBS.append(("A8lightfog", "single", ["light_fog"], A8_KW, seed))
for seed in SEEDS:
    JOBS.append(("A3lightfog", "single", ["light_fog"], A3_KW, seed))

def build_joint_ds(weathers, split, kwargs, seed=42):
    """多天气 ConcatDataset + 可选 WADS 混合"""
    parts = [RangeViewDataset(w, split, prefilter=kwargs.get("prefilter", False),
                              sim_aug=kwargs.get("sim_aug", False) and split=="train")
             for w in weathers]
    ds = ConcatDataset(parts) if len(parts) > 1 else parts[0]
    if kwargs.get("use_wads", False) and split == "train":
        RV = os.path.join(ROOT, "02_processed", "rangeview")
        wads_names = sorted(d for d in os.listdir(RV)
                            if d.startswith("wads_") and os.path.isdir(os.path.join(RV, d))
                            and os.path.exists(os.path.join(ROOT, "02_processed", "splits", f"{d}_split.json")))
        wd_parts = [RangeViewDataset(w, split, prefilter=kwargs.get("prefilter", False)) for w in wads_names]
        if wd_parts:
            wd = ConcatDataset(wd_parts)
            ratio = kwargs.get("wads_ratio", 0.5)
            n_wads = int(len(ds) * ratio / max(1 - ratio, 1e-6))
            # 【2026-11-30 GPT P1-3】seed 控制的无放回均匀抽样，替代旧版 range() 截断
            rng_w = np.random.RandomState(seed)
            pick = rng_w.choice(len(wd), size=min(n_wads, len(wd)), replace=False)
            ds = ConcatDataset([ds, Subset(wd, pick.tolist())])
    return ds

def try_load_pretrained(model, seed):
    """如果 s13 预训练权重存在，加载 encoder+seg_head（strict=False）"""
    p = os.path.join(RUNS, f"pretrained_kitti_s{seed}", "best.pth")
    if os.path.exists(p):
        sd = torch.load(p, map_location="cpu")
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"  已加载 KITTI 预训练权重（missing={len(missing)} unexpected={len(unexpected)}）")
        return True
    return False

def train_v2(name, seed, mode, weathers, kw):
    """统一训练函数（支持多天气 + 预训练初始化）"""
    torch.manual_seed(seed); np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = os.path.join(RUNS, f"{name}_s{seed}")
    if os.path.isdir(run_dir): shutil.rmtree(run_dir)
    os.makedirs(run_dir, exist_ok=True)
    ds = build_joint_ds(weathers, "train", kw, seed=seed)
    val = build_joint_ds(weathers, "val", kw, seed=seed)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=NW,
                    drop_last=True, pin_memory=True, persistent_workers=(NW > 0))
    vl = DataLoader(val, batch_size=BATCH, shuffle=False, num_workers=NW,
                    pin_memory=True, persistent_workers=(NW > 0))
    model = LiteUNet(2, NUM_CLASSES, kw.get("width", 32),
                     kw.get("use_denoise_head", False),
                     kw.get("use_conf_weight", False),
                     kw.get("use_uncertainty_head", False)).to(dev)
    try_load_pretrained(model, seed)
    opt = torch.optim.AdamW(model.parameters(), lr=LR_FT, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler()
    cls_w = torch.ones(NUM_CLASSES, device=dev); cls_w[0] = 0.0
    use_unc = kw.get("use_uncertainty_head", False)
    use_conf = kw.get("use_conf_weight", False)
    lam = kw.get("lambda1", 1.0)
    cfg = dict(exp_id=name, seed=seed, mode=mode, weathers=weathers,
               lambda1=lam, epochs=EPOCHS, lr=LR_FT, batch=BATCH,
               use_denoise_head=kw.get("use_denoise_head", False),
               use_uncertainty_head=use_unc, use_conf_weight=use_conf,
               use_wads=kw.get("use_wads", False), wads_ratio=kw.get("wads_ratio", 0),
               sim_aug=kw.get("sim_aug", False), params_M=round(count_params(model), 3))
    json.dump(cfg, open(os.path.join(run_dir, "config.yaml"), "w"), indent=1)
    log_path = os.path.join(run_dir, "log.csv")
    open(log_path, "w").write("epoch,train_loss,val_miou,minutes\n")
    best, bad, t0 = -1.0, 0, time.time()
    for ep in range(EPOCHS):
        model.train(); tot = 0.0
        for x, y, noise, m in dl:
            x, y, noise, m = x.to(dev), y.to(dev), noise.to(dev), m.to(dev)
            if kw.get("aug", False):
                drop = torch.rand(x.shape[0],1,x.shape[2],x.shape[3], device=dev) < 0.1
                x = x * (~drop).float()
            with torch.cuda.amp.autocast():
                # 【2026-11-30 GPT P1-3】与 s07 统一：有效标注点掩码 + 有效点数归一化
                valid = m.bool() & (y > 0)
                vf = valid.float()
                vsum = vf.sum().clamp(min=1.0)
                seg, nout = model(x)
                if use_unc and nout is not None:
                    s_ = nout.squeeze(1).clamp(-4.0, 4.0)
                    ce = F.cross_entropy(seg, y, weight=cls_w, reduction="none")
                    if use_conf:
                        w = torch.exp(-s_).detach()
                        lseg = ((w * ce) * vf).sum() / ((w * vf).sum().clamp(min=1.0))
                    else:
                        lseg = (ce * vf).sum() / vsum
                    with torch.no_grad():
                        p = F.softmax(seg, dim=1)
                        ent = -(p * F.log_softmax(seg, dim=1)).sum(1)
                    lunc = F.mse_loss(s_, ent, reduction="none")
                    loss = lseg + lam * 0.5 * (lunc * vf).sum() / vsum
                else:
                    ce = F.cross_entropy(seg, y, weight=cls_w, reduction="none")
                    lseg = (ce * vf).sum() / vsum
                    loss = lseg
                    if nout is not None:
                        nv = noise[valid]
                        pos_w = torch.clamp((nv==0).sum()/(nv>0).sum().clamp(min=1), 1, 20).float()
                        lno = F.binary_cross_entropy_with_logits(nout.squeeze(1), noise.float(), pos_weight=pos_w, reduction="none")
                        loss = loss + lam * (lno * vf).sum() / vsum
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.detach()  # GPU 上累加，移除每步同步，epoch 末一次取值
        sched.step()
        model.eval()
        # 【2026-11-30 GPT P1-3】全局每类 inter/union 累计，替代逐 batch 平均
        tot_inter = np.zeros(NUM_CLASSES, dtype=np.float64)
        tot_union = np.zeros(NUM_CLASSES, dtype=np.float64)
        with torch.inference_mode():
            for x, y, noise, m in vl:
                seg, _ = model(x.to(dev))
                pi, pu = miou_components_gpu(seg.argmax(1), y, m)
                tot_inter += pi; tot_union += pu
        avg_loss = float(tot/max(len(dl),1))
        vm = global_miou(tot_inter, tot_union); mins = (time.time()-t0)/60
        open(log_path, "a").write(f"{ep},{avg_loss:.4f},{vm:.4f},{mins:.1f}\n")
        print(f"[{name}_s{seed}] ep{ep} loss={avg_loss:.3f} val={vm:.4f} ({mins:.0f}min)")
        if vm > best: best, bad = vm, 0; torch.save(model.state_dict(), os.path.join(run_dir, "best.pth"))
        else:
            bad += 1
            if bad >= PATIENCE: break
    # 2026-11-30 玻尔P0-1：生效配置+代码SHA随checkpoint保存
    try:
        import config_loader as _cl
        _cl.save_run_signature(run_dir, extra={"exp_id": name, "seed": seed})
    except Exception as _e:
        print(f"  [warn] run_signature 保存失败: {_e}")
    return best

def load_progress():
    if os.path.exists(PROG): return json.load(open(PROG)).get("next", 0)
    return 0
def save_progress(n): json.dump({"next": n}, open(PROG, "w"))

def main():
    os.chdir(HERE)
    # 【2026-11-30】新增 --only 筛选：只跑论文实际引用的配置，跳过未引用的 43 个任务。
    # 用法：python s14_joint_train.py --only B1joint,O1joint,A3joint,B1pt,O1pt,O1lightfog
    # 只是运行筛选，不改任何训练数学（batch/lr/epochs/损失口径一致）。
    only = None
    for i, a in enumerate(sys.argv):
        if a == "--only" and i + 1 < len(sys.argv):
            only = set(x.strip() for x in sys.argv[i + 1].split(",") if x.strip())
    if only is not None:
        picked = [(n, m, w, k, s) for (n, m, w, k, s) in JOBS if n in only]
        print(f"[--only] 命中 {len(picked)}/{len(JOBS)} 个任务，配置={sorted(only)}")
        skipped = 0
        for idx, (name, mode, weathers, kw, seed) in enumerate(picked):
            logf = os.path.join(RUNS, f"{name}_s{seed}", "log.csv")
            # 【断点续跑】train_v2 开头会 rmtree 整个 run_dir；若该配置已跑满
            # EPOCHS，重启时跳过，避免误删已完成结果（仅影响运行调度，不改训练数学）。
            if os.path.exists(logf):
                n_ep = sum(1 for _ in open(logf)) - 1
                if n_ep >= EPOCHS:
                    skipped += 1
                    print(f"\n==== s14 筛选队列 {idx+1}/{len(picked)}: {name}_s{seed} 已完成({n_ep}ep)，跳过 ====")
                    continue
            print(f"\n==== s14 筛选队列 {idx+1}/{len(picked)}: {name}_s{seed} ====")
            train_v2(name, seed, mode, weathers, kw)
        print(f"[--only] 跳过已完成 {skipped} 个，本次实跑 {len(picked)-skipped} 个")
        return
    if "--all" in sys.argv[1:]:
        for i in range(load_progress(), len(JOBS)):
            name, mode, weathers, kw, seed = JOBS[i]
            print(f"\n==== s14 队列 {i+1}/{len(JOBS)}: {name} ====")
            train_v2(name, seed, mode, weathers, kw)
            save_progress(i+1)
        return
    nxt = load_progress()
    if nxt >= len(JOBS): print("s14 队列已完成"); return
    name, mode, weathers, kw, seed = JOBS[nxt]
    print(f"\n==== s14 队列 {nxt+1}/{len(JOBS)}: {name} ====")
    train_v2(name, seed, mode, weathers, kw)
    save_progress(nxt+1)

if __name__ == "__main__": main()
