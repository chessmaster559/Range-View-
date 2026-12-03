# -*- coding: utf-8 -*-
"""s07 本文联合网络训练（O1 及消融复用）。对应操作流程 3.6/3.7 节。
同时作为模型定义模块被 s04/s06/s08 导入（__main__ 保护，导入不触发训练）。

网络：深度可分离卷积 U-Net（≤5M 参数），分割头 + 不确定性预测头
（3.4 抽检 No-Go 后由伪噪声去噪头降级而来），异方差置信度加权缓解误差传播。
"""
import os
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
NUM_CLASSES = 20  # 与 SemanticKITTI 类别体系对齐（含 unlabeled=0）
NW = 4  # DataLoader 并行读盘进程数（2026-11-30 提速：只影响加载速度，不改训练数学）


# ---------------- 模型 ----------------
class DSConv(nn.Module):
    """深度可分离卷积块"""
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False)
        self.pw = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class LiteUNet(nn.Module):
    """No-Go 降级后(3.4 抽检 0.356<0.80):去噪头默认由不确定性预测头取代。
    use_uncertainty_head=True 时输出逐像素 log-variance s,用于异方差加权分割损失,
    不再依赖伪噪声标签;use_denoise_head 保留以支持 B3 基线复现。"""
    def __init__(self, in_ch=2, n_classes=NUM_CLASSES, width=32,
                 use_denoise_head=True, use_conf_weight=True,
                 use_uncertainty_head=False):
        super().__init__()
        self.use_denoise_head = use_denoise_head
        self.use_conf_weight = use_conf_weight
        self.use_uncertainty_head = use_uncertainty_head
        self.e1 = DSConv(in_ch, width)
        self.e2 = DSConv(width, width * 2, 2)
        self.e3 = DSConv(width * 2, width * 4, 2)
        self.e4 = DSConv(width * 4, width * 8, 2)
        self.d3 = DSConv(width * 8 + width * 4, width * 4)
        self.d2 = DSConv(width * 4 + width * 2, width * 2)
        self.d1 = DSConv(width * 2 + width, width)
        self.seg_head = nn.Conv2d(width, n_classes, 1)
        if use_denoise_head:
            self.noise_head = nn.Conv2d(width, 1, 1)
        if use_uncertainty_head:
            self.unc_head = nn.Conv2d(width, 1, 1)
        if use_conf_weight:
            self.alpha = nn.Parameter(torch.tensor(2.0))
            self.beta = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        f1 = self.e1(x)
        f2 = self.e2(f1)
        f3 = self.e3(f2)
        f4 = self.e4(f3)
        d3 = self.d3(torch.cat([F.interpolate(f4, scale_factor=2, mode="nearest"), f3], 1))
        d2 = self.d2(torch.cat([F.interpolate(d3, scale_factor=2, mode="nearest"), f2], 1))
        d1 = self.d1(torch.cat([F.interpolate(d2, scale_factor=2, mode="nearest"), f1], 1))
        seg = self.seg_head(d1)
        noise = self.noise_head(d1) if self.use_denoise_head else None
        unc = self.unc_head(d1) if self.use_uncertainty_head else None
        return seg, (noise if noise is not None else unc)


def count_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e6


# ---------------- 数据 ----------------
class RangeViewDataset(Dataset):
    """读取 02_processed/rangeview/{weather} 的 npz，按 split 过滤帧名。"""

    # SemanticKITTI 官方 learning_map（raw→train id），用于 WADS 标签重映射。
    # 110/111 为 WADS 特有 falling/accumulated snow：分割损失中视为 ignore(0)，
    # 其雪监督走独立的 snow 通道，不受此映射影响。
    _KITTI_REMAP = np.zeros(512, dtype=np.int64)
    for _k, _v in {10: 1, 11: 2, 13: 5, 15: 3, 16: 5, 18: 4, 20: 5, 30: 6, 31: 7,
                   32: 8, 40: 9, 44: 10, 48: 11, 49: 12, 50: 13, 51: 14, 52: 0,
                   60: 9, 70: 15, 71: 16, 72: 17, 80: 18, 81: 19, 99: 0,
                   110: 0, 111: 0, 252: 1, 253: 7, 254: 6, 255: 8,
                   256: 5, 257: 5, 258: 4, 259: 5}.items():
        _KITTI_REMAP[_k] = _v
    del _k, _v
    def __init__(self, weather, split, pseudo_dir=None, wads_dir=None, prefilter=False,
                 sim_aug=False):
        rv = os.path.join(ROOT, "02_processed", "rangeview", weather)
        with open(os.path.join(ROOT, "02_processed", "splits", f"{weather}_split.json")) as f:
            names = set(json.load(f)[split])
        self.files = [os.path.join(rv, n + ".npz") for n in sorted(names)]
        self.pseudo_dir = pseudo_dir
        self.prefilter = prefilter  # B2 两阶段：先做统计滤波去噪再送入网络
        self.split = split
        self.sim_aug = sim_aug and split == "train"  # 仿真增强只作用于训练划分
        # WADS 按序列命名 wads_11..wads_37，凡以 wads_ 开头的都含真实雪标注
        self.is_wads = str(weather).startswith("wads")
        # KITTI 序列命名 kitti_00..kitti_10，标签同为 SemanticKITTI 原始 id 空间，需重映射
        self.is_kitti = str(weather).startswith("kitti")

    def _sim_weather(self, x, mask):
        """A3 天气仿真增强：只改输入 x（range/intensity），不动标签/掩码。
        空间区块式启发式仿真——雨：2–4 个条带区块（沿扫描线近距离化+强度抬升）+近场散点；
        雪：4–8 个软散射斑（近距化+强度抬升）+空域漂浮回波。

        【2026-11-30 GPT 2.1 文码对齐】这是距离图像上的随机矩形条带/高斯斑启发式扰动，
        不是基于物理散射模型的雾/雪仿真；论文 2.4 节须如实描述，不得声称复现了文献[4]
        的物理退化模型。"""
        r, it = x[0], x[1]
        H, W = r.shape
        if np.random.rand() < 0.5:  # 雨
            for _ in range(np.random.randint(2, 5)):
                r0 = np.random.randint(0, max(1, H - 6))
                c0 = np.random.randint(0, max(1, W - 100))
                bh, bw = np.random.randint(5, 16), np.random.randint(120, 500)
                rows = slice(r0, min(H, r0 + bh))
                cols = slice(c0, min(W, c0 + bw))
                rr, cc = np.nonzero(mask[rows, cols])
                keep = np.random.rand(len(rr)) < 0.6
                rr, cc = rr[keep], cc[keep]
                rsub, isub = r[rows, cols], it[rows, cols]  # 基本切片=视图,写入会落到原图
                rsub[rr, cc] *= np.random.uniform(0.78, 0.92, len(rr))
                isub[rr, cc] = np.clip(isub[rr, cc] + np.random.uniform(0.08, 0.25, len(rr)), 0, 1)
            n = np.random.randint(200, 400)
            rr, cc = np.random.randint(0, H, n), np.random.randint(0, W, n)
            sel = mask[rr, cc]
            r[rr[sel], cc[sel]] *= np.random.uniform(0.72, 0.90, int(sel.sum()))
        else:  # 雪
            for _ in range(np.random.randint(4, 9)):
                cr, cc = np.random.randint(3, H - 4), np.random.randint(3, W - 4)
                rad = np.random.randint(4, 10)
                rr, ccg = np.mgrid[max(0, cr - rad):min(H, cr + rad + 1),
                                   max(0, cc - rad):min(W, cc + rad + 1)]
                g = np.exp(-((rr - cr) ** 2 + (ccg - cc) ** 2) / max(1.0, (rad / 2) ** 2))
                sel = mask[rr, ccg] > 0
                r[rr[sel], ccg[sel]] *= (1 - 0.40 * g[sel])
                it[rr[sel], ccg[sel]] = np.clip(it[rr[sel], ccg[sel]] + 0.18 * g[sel], 0, 1)
            n = np.random.randint(300, 600)
            rr, cc = np.random.randint(0, H, n), np.random.randint(0, W, n)
            sel = ~mask[rr, cc]
            r[rr[sel], cc[sel]] = np.random.uniform(2, 15, int(sel.sum()))
            it[rr[sel], cc[sel]] = np.random.uniform(0.05, 0.30, int(sel.sum()))
        x[0], x[1] = r, it
        return x

    @staticmethod
    def _stat_filter(range_img, mask):
        """3x3 邻域距离标准差滤波：std 过大的像素判为噪声并置零（B2 第一阶段）。
        用 uniform_filter 向量化计算 std=sqrt(E[x^2]-E[x]^2)，避免 generic_filter 的
        逐像素 Python 回调（那版单帧要 2 秒，不可用）。"""
        import scipy.ndimage as ndi
        f = mask.astype(np.float32)
        r = range_img.astype(np.float32) * f
        k = np.ones((3, 3), np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            cnt = ndi.convolve(f, k, mode="constant", cval=0.0)
            sm = ndi.convolve(r, k, mode="constant", cval=0.0)
            sm2 = ndi.convolve(r * r, k, mode="constant", cval=0.0)
            mean = sm / np.maximum(cnt, 1)
            var = np.maximum(sm2 / np.maximum(cnt, 1) - mean * mean, 0)
            std = np.sqrt(var)
        finite = cnt >= 3
        g = float(std[finite].mean()) if finite.any() else 0.0
        s = float(std[finite].std()) if finite.any() else 1.0
        keep = ((std <= g + s) | ~mask)
        out = range_img.copy()
        out[~keep & mask] = 0.0
        return out, keep

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        z = np.load(self.files[i])
        x = np.stack([z["range"], z["intensity"]]).astype(np.float32)
        y = z["label"].astype(np.int64)
        if self.is_wads or self.is_kitti:
            # WADS/KITTI 为 SemanticKITTI 原始 id 空间(含 110/111 雪、208-219 动态物等)：
            # 用官方 learning_map 重映射到训练 id；雪类/未定义类映射为 0(ignore)
            y = self._KITTI_REMAP[np.clip(y, 0, len(self._KITTI_REMAP) - 1)]
        else:
            # SemanticSTF yaml: 0=unlabeled, 1..19=类, 20=invalid(传感器失效)
            # invalid 必须忽略而非压入 19(traffic-sign)；越界值防御性钳制
            y[y == 20] = 0
            y = np.clip(y, 0, NUM_CLASSES - 1)
        mask = z["mask"]
        if self.prefilter:
            # B2：先统计滤波去噪，被判噪声的像素从 mask 中剔除，不参与训练
            r0 = x[0]
            r_filt, keep = self._stat_filter(r0, mask)
            x[0] = r_filt
            mask = mask & keep
        if self.sim_aug:
            x = self._sim_weather(x, mask)
        if self.is_wads:
            noise = z["snow"].astype(np.int64)  # 真实监督
        elif self.pseudo_dir:
            name = os.path.basename(self.files[i])
            noise = np.load(os.path.join(self.pseudo_dir, name))["noise"].astype(np.int64)
        else:
            noise = np.zeros_like(y)
        return (torch.from_numpy(x), torch.from_numpy(y),
                torch.from_numpy(noise), torch.from_numpy(mask))


# ---------------- 指标 ----------------
def miou(pred, target, mask, n_classes=NUM_CLASSES, ignore=0):
    ious = []
    for c in range(n_classes):
        if c == ignore:
            continue
        p = (pred == c) & mask
        t = (target == c) & mask
        u = (p | t).sum().item()
        if u == 0:
            continue
        ious.append((p & t).sum().item() / u)
    return float(np.mean(ious)) if ious else 0.0


def miou_components(pred, target, mask, n_classes=NUM_CLASSES, ignore=0):
    """返回每类 (inter, union) 计数向量，供跨 batch 全局累计 mIoU。

    【2026-11-30 GPT P1-3】逐 batch 求 mIoU 再平均会让小 batch 类别权重失衡；
    正确口径是在整个验证集上累计 inter/union 后一次求每类 IoU 再平均。
    """
    inter = np.zeros(n_classes, dtype=np.float64)
    union = np.zeros(n_classes, dtype=np.float64)
    for c in range(n_classes):
        if c == ignore:
            continue
        p = (pred == c) & mask
        t = (target == c) & mask
        inter[c] = (p & t).sum().item()
        union[c] = (p | t).sum().item()
    return inter, union


def global_miou(inter, union):
    """从累计的每类 inter/union 求全局 mIoU（跳过 union=0 的类）。"""
    ok = union > 0
    return float(np.mean(inter[ok] / union[ok])) if ok.any() else 0.0


def miou_components_gpu(pred, target, mask, n_classes=NUM_CLASSES, ignore=0):
    """GPU 混淆矩阵版 miou_components：一次 bincount 替代逐类 numpy 循环。
    inter/union 为整数计数，经 _verify_miou.py 60 组随机+边界样例验证与原
    miou_components 完全一致（bitwise），仅消除 pred 的 H2D 拷贝与 CPU 循环。
    返回与原版相同形状/类型的 (inter, union) float64 numpy 数组。
    """
    dev = pred.device
    if target.device != dev:
        target = target.to(dev)
    if mask.device != dev:
        mask = mask.to(dev)
    mask_b = mask.bool()
    idx = (pred.long() * n_classes + target.long())[mask_b]
    cm = torch.bincount(idx, minlength=n_classes * n_classes)
    cm = cm.reshape(n_classes, n_classes).to(torch.float64)
    inter = cm.diagonal().clone()
    union = (cm.sum(dim=1) + cm.sum(dim=0) - inter).clone()
    if ignore is not None and 0 <= ignore < n_classes:
        inter[ignore] = 0.0
        union[ignore] = 0.0
    return inter.cpu().numpy(), union.cpu().numpy()


def noise_prf1(pred, target, mask):
    p = (pred > 0) & mask
    t = (target > 0) & mask
    tp = (p & t).sum().item()
    prec = tp / max(p.sum().item(), 1)
    rec = tp / max(t.sum().item(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return prec, rec, f1


# ---------------- 训练 ----------------
def train_one(exp_id, seed, train_weather, lambda1=1.0, epochs=50, width=32,
              use_denoise_head=True, use_conf_weight=True, use_pseudo=True,
              use_wads=True, wads_ratio=0.5, aug=False, prefilter=False, data_frac=1.0,
              lr=1e-3, batch=4, patience=10, log_suffix="", use_uncertainty_head=False,
              sim_aug=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = os.path.join(ROOT, "04_runs", f"{exp_id}_s{seed}{log_suffix}")
    os.makedirs(run_dir, exist_ok=True)

    # 不确定性头模式下不需要伪噪声监督(异方差加权绕开伪标签);B3 去噪头模式才读 pseudo
    pseudo = os.path.join(ROOT, "02_processed", "pseudolabel") if (use_pseudo and not use_uncertainty_head) else None
    ds = RangeViewDataset(train_weather, "train", pseudo_dir=pseudo, prefilter=prefilter,
                          sim_aug=sim_aug)
    if use_wads:
        # WADS 按序列拆分为 wads_11..wads_37，逐一读取各序列的 train 划分后合并
        wads_root = os.path.join(ROOT, "02_processed", "rangeview")
        wads_names = sorted(d for d in os.listdir(wads_root)
                            if d.startswith("wads_") and os.path.isdir(os.path.join(wads_root, d))
                            and os.path.exists(os.path.join(ROOT, "02_processed", "splits", f"{d}_split.json")))
        wd_parts = [RangeViewDataset(w, "train", prefilter=prefilter) for w in wads_names]
        if wd_parts:
            wd = torch.utils.data.ConcatDataset(wd_parts)
            n_wads = int(len(ds) * wads_ratio / max(1 - wads_ratio, 1e-6))
            # 【2026-11-30 GPT P1-3】旧版 range() 截断=永远只取前 n_wads 帧（集中在少数序列），
            # 改为 seed 控制的无放回均匀随机抽样，保证复现性且消除序列偏置。
            rng_w = np.random.RandomState(seed)
            pick = rng_w.choice(len(wd), size=min(n_wads, len(wd)), replace=False)
            ds = torch.utils.data.ConcatDataset([ds, torch.utils.data.Subset(wd, pick.tolist())])
    if data_frac < 1.0:
        ds = torch.utils.data.Subset(ds, range(int(len(ds) * data_frac)))
    val = RangeViewDataset(train_weather, "val", pseudo_dir=pseudo, prefilter=prefilter)
    # 【2026-11-30 提速】仅提升数据加载并行度，不改 batch/lr/epochs（冻结协议不受影响）。
    # 实测 batch=4：nw=0 141ms/batch → nw=4 50ms/batch（约 2.8x）。不影响梯度数学与结果数值。
    dl = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=NW,
                    drop_last=True, pin_memory=True, persistent_workers=(NW > 0))
    vl = DataLoader(val, batch_size=batch, shuffle=False, num_workers=NW,
                    pin_memory=True, persistent_workers=(NW > 0))

    model = LiteUNet(2, NUM_CLASSES, width, use_denoise_head, use_conf_weight,
                     use_uncertainty_head).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.cuda.amp.GradScaler()
    cls_w = torch.ones(NUM_CLASSES, device=dev)
    cls_w[0] = 0.0  # unlabeled 不计损失

    cfg = dict(exp_id=exp_id, seed=seed, train_weather=train_weather, lambda1=lambda1,
               epochs=epochs, width=width, use_denoise_head=use_denoise_head,
               use_uncertainty_head=use_uncertainty_head,
               use_conf_weight=use_conf_weight, use_pseudo=use_pseudo, use_wads=use_wads,
               wads_ratio=wads_ratio, aug=aug, prefilter=prefilter, sim_aug=sim_aug,
               data_frac=data_frac,
               lr=lr, batch=batch, params_M=round(count_params(model), 3))
    with open(os.path.join(run_dir, "config.yaml"), "w") as f:
        json.dump(cfg, f, indent=1, ensure_ascii=False)

    log_path = os.path.join(run_dir, "log.csv")
    with open(log_path, "w") as f:
        f.write("epoch,train_loss,val_miou,val_noise_f1,minutes\n")

    best, bad, t0 = -1.0, 0, time.time()
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for x, y, noise, m in dl:
            # 所有张量都必须搬到同一设备，否则 cross_entropy/BCE 会报 device 不匹配
            x, y, noise, m = x.to(dev), y.to(dev), noise.to(dev), m.to(dev)
            if aug:
                # 【2026-11-30 GPT 2.1 文码对齐】B5 实际是全图 10% 均匀随机像素丢弃，
                # 并非按距离环的几何感知点丢弃，也不是文献[9]的复现；论文 3.2 节须如实命名。
                drop = torch.rand(x.shape[0], 1, x.shape[2], x.shape[3], device=dev) < 0.1
                x = x * (~drop).float()
            with torch.cuda.amp.autocast():
                # 【2026-11-30 GPT P1-3】统一有效掩码与归一化：m 仅表示传感器有效点，
                # y==0 是未标注类，不得进入 lseg/lunc/lno；全部分支按有效标注点数归一化，
                # 消除旧版 .mean()（分母=全图 H×W）与 .sum()/m.sum() 约 3 倍梯度差距。
                valid = m.bool() & (y > 0)
                vf = valid.float()
                vsum = vf.sum().clamp(min=1.0)
                seg, nout = model(x)
                if use_uncertainty_head and nout is not None:
                    # 不确定性头(O1,No-Go 降级后):自蒸馏设计——
                    # 副头 s 蒸馏分割头自身的预测熵(stop-gradient),无需任何外部噪声标签;
                    # 置信度加权 w=exp(-s) 使用 detach 的 s,切断 CE 与 s 的退化反馈
                    # (旧式 exp(-s)*CE+λ1*s 联合优化在分类 CE 上不稳定,实测 loss 塌缩/负损失,
                    #  详见「12 异常记录」2026-11-22 两条)
                    s_ = nout.squeeze(1).clamp(-4.0, 4.0)
                    ce = F.cross_entropy(seg, y, weight=cls_w, reduction="none")
                    if use_conf_weight:
                        w = torch.exp(-s_).detach()
                        lseg = ((w * ce) * vf).sum() / ((w * vf).sum().clamp(min=1.0))
                    else:
                        # A2 消融:去掉不确定性置信度加权,CE 回归普通形式
                        lseg = (ce * vf).sum() / vsum
                    with torch.no_grad():
                        p = F.softmax(seg, dim=1)
                        ent = -(p * F.log_softmax(seg, dim=1)).sum(1)  # 逐像素预测熵
                    lunc = F.mse_loss(s_, ent, reduction="none")
                    loss = lseg + lambda1 * 0.5 * (lunc * vf).sum() / vsum
                else:
                    ce = F.cross_entropy(seg, y, weight=cls_w, reduction="none")
                    if use_conf_weight and nout is not None:
                        # 【2026-11-30 修复广播bug】nout squeeze 后与 [B,H,W] 的 ce/vf 对齐，
                        # 避免静默广播成 [B,B,H,W] 造成跨帧错配梯度。
                        w = torch.sigmoid(model.alpha * (1 - torch.sigmoid(nout.squeeze(1))) + model.beta)
                        lseg = (ce * w * vf).sum() / vsum
                    else:
                        lseg = (ce * vf).sum() / vsum
                    loss = lseg
                    if nout is not None:
                        nv = noise[valid]  # pos_weight 也只统计有效标注点
                        pos_w = torch.clamp((nv == 0).sum() / (nv > 0).sum().clamp(min=1), 1, 20).float()
                        lno = F.binary_cross_entropy_with_logits(
                            nout.squeeze(1), noise.float(),
                            pos_weight=pos_w, reduction="none")
                        loss = loss + lambda1 * (lno * vf).sum() / vsum
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
        sched.step()

        model.eval()
        # 【2026-11-30 GPT P1-3】验证 mIoU 改为全局每类 inter/union 累计
        tot_inter = np.zeros(NUM_CLASSES, dtype=np.float64)
        tot_union = np.zeros(NUM_CLASSES, dtype=np.float64)
        f1s = []
        with torch.no_grad():
            for x, y, noise, m in vl:
                x, m = x.to(dev), m.to(dev)
                seg, nout = model(x)
                pi, pu = miou_components(seg.argmax(1).cpu(), y, m.cpu())
                tot_inter += pi
                tot_union += pu
                if nout is not None and not use_uncertainty_head:
                    # 去噪头模式才计算噪声 F1;不确定性头输出 log-variance,无二值噪声 F1
                    f1s.append(noise_prf1(nout.squeeze(1).cpu(), noise, m.cpu())[2])
        vm = global_miou(tot_inter, tot_union)
        vf1 = float(np.mean(f1s)) if f1s else 0.0
        mins = (time.time() - t0) / 60
        with open(log_path, "a") as f:
            f.write(f"{ep},{tot / max(len(dl),1):.4f},{vm:.4f},{vf1:.4f},{mins:.1f}\n")
        print(f"[{exp_id}_s{seed}] ep{ep} loss={tot / max(len(dl),1):.3f} val_mIoU={vm:.4f} val_noiseF1={vf1:.4f}")
        if vm > best:
            best, bad = vm, 0
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pth"))
        else:
            bad += 1
            if bad >= patience:
                break
    # 2026-11-30 玻尔P0-1：生效配置+代码SHA随checkpoint保存
    try:
        import config_loader as _cl
        _cl.save_run_signature(run_dir, extra={"exp_id": exp_id, "seed": seed})
    except Exception as _e:
        print(f"  [warn] run_signature 保存失败: {_e}")
    return best


ABLATIONS = {  # 与记录表「6 消融结果」一致(3.4 No-Go 降级后)
    # O1:不确定性预测头取代伪噪声去噪头,伪标签不再参与;WADS 保留作真实雪域数据
    "O1": dict(use_uncertainty_head=True, use_denoise_head=False, use_pseudo=False),
    "A1": dict(use_uncertainty_head=False, use_denoise_head=False, use_pseudo=False),  # 去不确定性头:纯分割+数据混合
    "A2": dict(use_uncertainty_head=True, use_denoise_head=False, use_pseudo=False,
               use_conf_weight=False),  # 去置信度加权
    "A4": dict(use_uncertainty_head=True, use_denoise_head=False, use_pseudo=False, width=16),
    "A7": dict(use_pseudo=True, use_denoise_head=True),  # 仅伪标签去噪监督(旧路线,对照)
    "A8": dict(use_uncertainty_head=True, use_denoise_head=False, use_pseudo=False,
               use_wads=False),
    # A3(语义修正):O1 + 天气仿真增强(原表“去仿真增强”语义反转——增强从未进入 O1,此为增强增量实验)
    "A3": dict(use_uncertainty_head=True, use_denoise_head=False, use_pseudo=False,
               sim_aug=True),
}

# ---------------- 无参数一键队列模式（PyCharm 绿色按钮直接运行本文件） ----------------
# 每次点击运行 = 执行队列中的下一个任务（一个实验 x 一个种子），自动删除旧 run 目录、
# 训练后打印汇总并推进进度（存于 03_code/.progress_s07.json，删除该文件可重置整个队列）。
# 带命令行参数运行时行为与原来完全一致，不受队列模式影响。

def _log_summary(runs_dir, exp_id, seed):
    import csv as _csv
    p = os.path.join(runs_dir, "%s_s%d" % (exp_id, seed), "log.csv")
    try:
        rows = list(_csv.DictReader(open(p, encoding="utf-8")))
        n = len(rows)
        best = max(float(r["val_miou"]) for r in rows) if rows else float("nan")
        print("[汇总] %s_s%d: epochs=%d, best val_mIoU=%.4f" % (exp_id, seed, n, best))
    except Exception as e:
        print("[汇总] %s_s%d: log 读取失败 %s" % (exp_id, seed, e))


def run_queue(jobs, script_name, state_name):
    import subprocess
    import shutil
    import sys as _sys
    code_dir = os.path.dirname(os.path.abspath(__file__))
    runs_dir = os.path.join(ROOT, "04_runs")
    spath = os.path.join(code_dir, state_name)
    idx = 0
    if os.path.exists(spath):
        try:
            idx = int(json.load(open(spath, encoding="utf-8")).get("next", 0))
        except Exception:
            idx = 0
    if idx >= len(jobs):
        print("队列已全部完成（%d/%d）。如需从头重跑请删除：%s" % (len(jobs), len(jobs), spath))
        return
    exp_id, seed, extra = jobs[idx]
    print("==== 队列进度 %d/%d：训练 %s seed=%d ====" % (idx + 1, len(jobs), exp_id, seed))
    d = os.path.join(runs_dir, "%s_s%d" % (exp_id, seed))
    if os.path.isdir(d):
        shutil.rmtree(d)
        print("[清理] 已删除旧目录 %s_s%d" % (exp_id, seed))
    cmd = [_sys.executable, os.path.join(code_dir, script_name),
           "--exp_id", exp_id, "--seed", str(seed)] + list(extra)
    rc = subprocess.run(cmd, cwd=code_dir).returncode
    if rc != 0:
        print("[失败] %s seed=%d 退出码=%d，进度未推进。把报错发给助手，修复后再次点击运行即可重试本任务。"
              % (exp_id, seed, rc))
        _sys.exit(1)
    _log_summary(runs_dir, exp_id, seed)
    json.dump({"next": idx + 1}, open(spath, "w", encoding="utf-8"))
    if idx + 1 >= len(jobs):
        print("本队列已全部完成（%d/%d）OK —— 请叫助手做最终核对。" % (len(jobs), len(jobs)))
    else:
        nxt = jobs[idx + 1]
        print("下一个任务：%s seed=%d（再次点击运行即执行）" % (nxt[0], nxt[1]))
        if nxt[0] != exp_id:
            print("【检查点】%s 的 3 个种子已全部完成，建议叫助手核对结果后再继续。" % exp_id)


QUEUE_S07 = [
    ("O1", 42, []), ("O1", 123, []), ("O1", 2024, []),
    ("A1", 42, []), ("A1", 123, []), ("A1", 2024, []),
    ("A2", 42, []), ("A2", 123, []), ("A2", 2024, []),
    ("A3", 42, []), ("A3", 123, []), ("A3", 2024, []),
    ("A4", 42, []), ("A4", 123, []), ("A4", 2024, []),
    ("A7", 42, []), ("A7", 123, []), ("A7", 2024, []),
    ("A8", 42, []), ("A8", 123, []), ("A8", 2024, []),
]

if __name__ == "__main__":
    import sys as _sys
    if len(_sys.argv) == 1:
        run_queue(QUEUE_S07, "s07_train_joint.py", ".progress_s07.json")
        _sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_id", default="O1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_weather", default="dense_fog")
    ap.add_argument("--lambda1", type=float, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--no_frozen", action="store_true", help="忽略 frozen_config.json(调试用)")
    args = ap.parse_args()

    # 流程纪律:主实验/消融参数一律以 frozen_config.json 为唯一来源
    frozen = {}
    fpath = os.path.join(ROOT, "06_archive", "frozen_config.json")
    if not args.no_frozen and os.path.exists(fpath):
        frozen = json.load(open(fpath, encoding="utf-8"))
        print(f"[frozen] 已加载冻结配置 λ1={frozen.get('lambda1')} "
              f"wads_ratio={frozen.get('wads_ratio')}({frozen.get('wads_ratio_name')}) "
              f"epochs={frozen.get('epochs')}")
    kw = dict(ABLATIONS.get(args.exp_id, {}))
    if args.exp_id == "A5":
        args.lambda1 = 0.5
    if args.exp_id == "A6":
        args.lambda1 = 2.0
    lam = args.lambda1 if args.lambda1 is not None else frozen.get("lambda1", 1.0)
    eps = args.epochs if args.epochs is not None else frozen.get("epochs", 50)
    kw.setdefault("wads_ratio", frozen.get("wads_ratio", 0.5))
    train_one(args.exp_id, args.seed, args.train_weather, lambda1=lam,
              epochs=eps, **kw)
