# -*- coding: utf-8 -*-
"""s06 先导试验：3×3 网格（WADS 数据混合比 × λ1）小跑，冻结参数并算 SHA-256。对应操作流程 3.5 节。

3.4 抽检 No-Go(0.356<0.80)后:O1 采用不确定性预测头,λ1 含义改为不确定性正则权重,
WADS 比例改为真实雪域数据混合比(不再有伪标签采样)。
输出：06_archive/frozen_config.json + frozen_config.sha256
选定准则：验证集 mIoU 优先；并列时取 λ1 较小者。
sanity 门：先导验证 mIoU 若低于 B1 验证 mIoU，打印警告并退出码 2（停手查实现）。
"""
import os
import json
import hashlib
import itertools
import numpy as np
from s07_train_joint import train_one, ROOT

RATIOS = [1 / 3, 0.5, 2 / 3]      # WADS 数据混合占比：对应 1:2 / 1:1 / 2:1
RATIO_NAMES = {1 / 3: "1:2", 0.5: "1:1", 2 / 3: "2:1"}
LAMBDAS = [0.5, 1.0, 2.0]
PILOT_EPOCHS = 10
PILOT_FRAC = 0.2
B1_VAL_MIOU = 0.2491  # B1_s42 验证 mIoU（sanity 门用）


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def main():
    # 同预算参照:纯分割基线跑与先导完全相同的预算(20% 数据、10 epoch)。
    # 原 sanity 门直接对比 B1(100% 数据 50 epoch)口径不对等,必然误拦(2026-11-22 修正,记异常台账)
    print("=== 先跑同预算参照 PILOTREF(纯分割,20%数据×10epoch)===")
    ref_miou = train_one("PILOTREF", seed=42, train_weather="dense_fog", lambda1=1.0,
                         epochs=PILOT_EPOCHS, data_frac=PILOT_FRAC,
                         use_denoise_head=False, use_uncertainty_head=False,
                         use_conf_weight=False, use_pseudo=False, use_wads=False)
    print(f"参照 mIoU = {ref_miou:.4f}")

    results = []
    for ratio, lam in itertools.product(RATIOS, LAMBDAS):
        print(f"\n=== 先导组合 WADS混合比={RATIO_NAMES[ratio]} λ1(不确定性正则)={lam} ===")
        vm = train_one("PILOT", seed=42, train_weather="dense_fog", lambda1=lam,
                       epochs=PILOT_EPOCHS, data_frac=PILOT_FRAC, wads_ratio=ratio,
                       use_uncertainty_head=True, use_denoise_head=False, use_pseudo=False,
                       log_suffix=f"_r{RATIO_NAMES[ratio].replace(':', '-')}_l{lam}")
        results.append({"ratio": RATIO_NAMES[ratio], "wads_ratio": ratio,
                        "lambda1": lam, "val_miou": vm})
        print(f"→ 验证 mIoU = {vm:.4f}")

    best = max(results, key=lambda r: (r["val_miou"], -r["lambda1"]))
    print(f"\n选定：WADS混合比={best['ratio']} λ1={best['lambda1']}（val mIoU={best['val_miou']:.4f}）")
    print(f"信息参考：B1 全量验证 mIoU=0.2491（口径不同,不作门）；同预算参照={ref_miou:.4f}")

    if best["val_miou"] < ref_miou:
        print("!! sanity 门未过：先导最优低于同预算纯分割参照，联合网络实现有问题——停手查实现，不许硬上主实验")
        raise SystemExit(2)

    cfg = {
        "resolution": [64, 2048], "batch": 4, "amp": True, "max_params_M": 5,
        "optimizer": "AdamW", "lr": 1e-3, "weight_decay": 1e-4, "scheduler": "cosine",
        "epochs": 50, "patience": 10, "seeds": [42, 123, 2024],
        "train_weather": "dense_fog", "test_weathers": ["snow", "rain", "light_fog"],
        "use_uncertainty_head": True, "use_denoise_head": False,
        "wads_ratio": best["wads_ratio"], "wads_ratio_name": best["ratio"],
        "lambda1": best["lambda1"],
        "pseudo_audit_accuracy": 0.356, "pseudo_audit_threshold": 0.80,
        "sanity_ref_miou": ref_miou,
        "pilot_grid": results,
    }
    arch = os.path.join(ROOT, "06_archive")
    os.makedirs(arch, exist_ok=True)
    path = os.path.join(arch, "frozen_config.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1, ensure_ascii=False)
    digest = sha256_of(path)
    with open(os.path.join(arch, "frozen_config.sha256"), "w") as f:
        f.write(f"{digest}  {path}\n")
    print(f"\n参数已冻结 → {path}\nSHA-256 = {digest}\n填入记录表「2 开工参数」先导试验网格底部；此后训练一律读取本文件。")


if __name__ == "__main__":
    main()
