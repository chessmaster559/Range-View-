# -*- coding: utf-8 -*-
"""s12 逐类 IoU + 不确定度 AUROC 校验（补审稿风险缺口，2026-11-23 新增）。

对应论文承诺：
  ① 逐类 IoU（3.1 承诺"分割 mIoU 及逐类 IoU"）——对 B1/B2/A8/O1 在浓雾测试集
    输出 19 类逐类 IoU（3 种子均值±SD），写 05_results/perclass_summary.csv
  ② 不确定度校验（回应"副头 s 是否真的预测误分"）——对 O1/A8 计算逐像素
    log-variance s 预测"误分像素"的 AUROC（浓雾测试集，3 种子均值）

用法：PyCharm 绿色按钮直接点，或命令行 python s12_eval_perclass.py
耗时约 8~12 分钟（4 配置×3 种子×25 帧浓雾测试集 + AUROC 统计）。
输出全部只写 05_results，不改训练产物。
"""
import os
import sys
import csv
import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, HERE)
import s07_train_joint as s07
from s07_train_joint import LiteUNet, RangeViewDataset, NUM_CLASSES, ROOT as S07_ROOT

RUNS = os.path.join(ROOT, "04_runs")
RES = os.path.join(ROOT, "05_results")
WEATHER = "dense_fog"
SEEDS = (42, 123, 2024)
# 逐类 IoU 看这 4 个配置；AUROC 只看带不确定性头的 O1/A8
PERCLASS_CFG = ["B1", "B2", "A8", "O1"]
AUC_CFG = ["O1", "A8"]

CLASSES = {  # semantic-kitti learning_map 训练 id → 名称（0=ignore 不评）
    1: "car", 2: "bicycle", 3: "motorcycle", 4: "truck", 5: "other-vehicle",
    6: "person", 7: "bicyclist", 8: "motorcyclist", 9: "road", 10: "parking",
    11: "sidewalk", 12: "other-ground", 13: "building", 14: "fence",
    15: "vegetation", 16: "trunk", 17: "pole", 18: "traffic-sign", 19: "sky",
}


def load_model(exp, seed):
    run_dir = os.path.join(RUNS, "%s_s%d" % (exp, seed))
    import yaml
    cfg = yaml.safe_load(open(os.path.join(run_dir, "config.yaml"), encoding="utf-8"))
    model = LiteUNet(2, NUM_CLASSES, int(cfg.get("width", 32)),
                     use_denoise_head=bool(cfg.get("use_denoise_head", False)),
                     use_conf_weight=bool(cfg.get("use_conf_weight", False)),
                     use_uncertainty_head=bool(cfg.get("use_uncertainty_head", False)))
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pth"),
                                     map_location="cpu"))
    model.eval()
    return model, bool(cfg.get("use_uncertainty_head", False))


def eval_one(exp, seed, dev):
    """返回 (逐类交并比 dict, auroc 或 nan)。"""
    model, use_unc = load_model(exp, seed)
    model.to(dev)
    ds = RangeViewDataset(WEATHER, "test")
    dl = DataLoader(ds, batch_size=4, shuffle=False, num_workers=0)
    inter = np.zeros(NUM_CLASSES); union = np.zeros(NUM_CLASSES)
    s_all, err_all = [], []
    with torch.no_grad():
        for x, y, noise, m in dl:
            seg, nout = model(x.to(dev))
            pred = seg.argmax(1).cpu()
            for b in range(x.shape[0]):
                mb = m[b].bool()
                pb, yb = pred[b], y[b]
                for c in range(1, NUM_CLASSES):
                    p = (pb == c) & mb; t = (yb == c) & mb
                    inter[c] += (p & t).sum().item()
                    union[c] += (p | t).sum().item()
                if use_unc and nout is not None:
                    valid = mb & (yb > 0)          # 类0=ignore，与 s08 口径一致
                    sb = nout[b, 0].cpu().numpy()[valid.numpy()]
                    eb = (pb.numpy() != yb.numpy())[valid.numpy()]
                    s_all.append(sb.astype(np.float32))
                    err_all.append(eb)
    perclass = {c: (inter[c] / union[c] if union[c] > 0 else np.nan)
                for c in range(1, NUM_CLASSES)}
    auroc = np.nan
    if s_all:
        sv = np.concatenate(s_all); ev = np.concatenate(err_all)
        if 0 < ev.sum() < len(ev):              # 既有误分也有正确才可算
            from sklearn.metrics import roc_auc_score
            auroc = float(roc_auc_score(ev, sv))
    return perclass, auroc


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("设备:", dev)
    out_path = os.path.join(RES, "perclass_summary.csv")
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["exp_id", "class_id", "class_name", "iou_mean", "iou_sd"])
        perclass_res = {}
        for exp in PERCLASS_CFG:
            seeds_iou = []
            for seed in SEEDS:
                pc, _ = eval_one(exp, seed, dev)
                seeds_iou.append(pc)
                print("[%s_s%d] 逐类 IoU 完成" % (exp, seed))
            perclass_res[exp] = seeds_iou
            for c in range(1, NUM_CLASSES):
                vals = [pc[c] for pc in seeds_iou if not np.isnan(pc[c])]
                if vals:
                    w.writerow([exp, c, CLASSES.get(c, "?"),
                                round(float(np.mean(vals)), 4),
                                round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4)])

        auc_res = {}
        for exp in AUC_CFG:
            vals = []
            for seed in SEEDS:
                _, auc = eval_one(exp, seed, dev)
                if not np.isnan(auc):
                    vals.append(auc)
                print("[%s_s%d] AUROC = %s" % (exp, seed, "nan" if np.isnan(auc) else "%.4f" % auc))
            # 【2026-11-30 GPT P1-4】与逐类 IoU 统一为样本标准差 ddof=1
            auc_res[exp] = ((float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
                            if vals else (np.nan, np.nan))

    print("\n===== 结果汇总 =====")
    print("-- 逐类 IoU（浓雾测试集，3 种子均值）--")
    hdr = "%-6s" % "配置" + "".join("%-13s" % CLASSES[c][:6] for c in sorted(CLASSES) if any(
        not np.isnan(pc[0][c]) for pc in perclass_res.values()))
    print(hdr)
    for exp, seeds_iou in perclass_res.items():
        line = "%-6s" % exp
        for c in sorted(CLASSES):
            vals = [pc[c] for pc in seeds_iou if not np.isnan(pc[c])]
            line += "%-13s" % ("%.3f" % np.mean(vals) if vals else "—")
        print(line)
    print("\n-- 不确定度 AUROC（s 预测误分像素，浓雾测试集）--")
    for exp, (m, sd) in auc_res.items():
        print("%s: AUROC = %.4f ± %.4f" % (exp, m, sd))
        if not np.isnan(m):
            verdict = ("副头携带真实误分信息（AUROC>0.7）" if m > 0.7 else
                       "弱信息（0.6~0.7，如实报告）" if m > 0.6 else
                       "接近随机（≤0.6，如实报告：副头不确定性无判别力）")
            print("  判读：%s" % verdict)
    print("\n逐类 CSV →", out_path)
    print("完成 OK —— 把本窗口输出发给助手回填论文。")


if __name__ == "__main__":
    main()
