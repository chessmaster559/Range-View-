# -*- coding: utf-8 -*-
"""s04 基线训练（B1 官方式 range-view 基线、B2 两阶段串行、B3 Lee 式逐点去噪）。
对应操作流程 3.3 节。B4(RainMamba)引用公布值，B5(几何点丢弃)见 --aug point_drop。

用法示例：
  python s04_train_baseline.py --exp_id B1 --seed 42 --train_weather dense_fog
  python s04_train_baseline.py --exp_id B2 --seed 42 --prefilter stat   # 两阶段串行
  python s04_train_baseline.py --exp_id B5 --seed 42 --aug point_drop   # 几何点丢弃增强
"""
import argparse
from s07_train_joint import train_one, RangeViewDataset, ROOT, run_queue
import os
import json


# 【2026-11-30 GPT ⑤】原在本文件的 statistical_filter / point_drop_aug 为从未被调用的
# 死代码：实际执行位于 s07_train_joint.RangeViewDataset._stat_filter 与 train_one 的 aug 分支。
# 已删除以避免"改了死函数以为生效"的复核陷阱。B2 的 --prefilter stat 与 B5 的
# --aug point_drop 仍由 s04 队列透传给 s07，行为不变。


# ---------------- 无参数一键队列模式（PyCharm 绿色按钮直接运行本文件） ----------------
# 每次点击运行 = 执行 B 系列队列中的下一个任务；进度存于 03_code/.progress_s04.json
# （删除该文件可重置队列）。带命令行参数运行时行为与原来完全一致。
QUEUE_S04 = [
    ("B1", 42, []), ("B1", 123, []), ("B1", 2024, []),
    ("B2", 42, ["--prefilter", "stat"]), ("B2", 123, ["--prefilter", "stat"]),
    ("B2", 2024, ["--prefilter", "stat"]),
    ("B3", 42, []), ("B3", 123, []), ("B3", 2024, []),
    ("B5", 42, ["--aug", "point_drop"]), ("B5", 123, ["--aug", "point_drop"]),
    ("B5", 2024, ["--aug", "point_drop"]),
]

if __name__ == "__main__":
    import sys as _sys
    if len(_sys.argv) == 1:
        run_queue(QUEUE_S04, "s04_train_baseline.py", ".progress_s04.json")
        _sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_id", default="B1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_weather", default="dense_fog")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--prefilter", default="", choices=["", "stat"])
    ap.add_argument("--aug", default="", choices=["", "point_drop"])
    args = ap.parse_args()

    # B1：分割头单任务的 range-view 基线（与官方基线同构的轻量版）
    # B2：先用 statistical_filter 去噪再训练（两阶段）；B3：去噪头单任务（去噪后接同一分割）
    # B5：use_pseudo=False, use_wads=False + point_drop 增强
    kw = dict(use_denoise_head=False, use_conf_weight=False,
              use_pseudo=False, use_wads=False)
    if args.exp_id == "B3":
        kw = dict(use_denoise_head=True, use_conf_weight=False,
                  use_pseudo=True, use_wads=True, lambda1_note="B3")
    # prefilter / aug 必须真正传给 train_one，否则 B2/B5 会退化成与 B1 完全相同
    train_one(args.exp_id, args.seed, args.train_weather,
              epochs=args.epochs, prefilter=(args.prefilter == "stat"),
              aug=(args.aug == "point_drop"),
              **{k: v for k, v in kw.items() if k != "lambda1_note"})
