# -*- coding: utf-8 -*-
"""s15 全矩阵评估（12 方向 leave-one-out，对应 4.1(3)）。

自动检测哪些 (exp_id, seed, test_weather) 已在 eval_summary.csv 中存在，
只评估缺失的组合。覆盖 4 训练天气 × 3 测试天气 = 12 方向。

【统一口径（2026-11-24 定）】leave-one-out 泛化矩阵采用第二轮预训练版模型（`*pt` 后缀），
全部走 KITTI 预训练 + lr=1e-4 协议。第一轮无预训练版（B1/O1/A8/A3 及 *snow/*rain）
作为"预训练敏感性分析对照组"单独评估（见 CONTROLS），不混入主矩阵。

评估配置（每方向，预训练版）：
  - dense_fog 训练方向 → B1pt/O1pt/A8pt/A3pt
  - snow 训练方向      → B1snowpt/O1snowpt/A8snowpt/A3snowpt
  - rain 训练方向      → B1rainpt/O1rainpt/A8rainpt/A3rainpt
  - light_fog 训练方向 → B1lightfog/O1lightfog/A8lightfog/A3lightfog（第一轮未训，无 pt）
  - joint（四天气联合）→ B1joint/O1joint/A3joint，评估 4 天气

前置条件：所有模型由 s14 生成（KITTI 预训练 + lr=1e-4）。
用法：python s15_full_matrix_eval.py（手动运行，不会自动触发）
"""
import os, sys, csv
import numpy as np, torch
from torch.utils.data import DataLoader

try: sys.stdout.reconfigure(encoding="utf-8")
except: pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, HERE)
import s07_train_joint as s07
from s07_train_joint import LiteUNet, RangeViewDataset, NUM_CLASSES
import s08_eval as s08

RUNS = os.path.join(ROOT, "04_runs")
EVAL_CSV = os.path.join(ROOT, "05_results", "eval_summary.csv")
SEEDS = (42, 123, 2024)
# 12 方向：(训练天气, 测试天气)，排除同天气
DIRECTIONS = [
    ("dense_fog", "snow"), ("dense_fog", "rain"), ("dense_fog", "light_fog"),
    ("snow", "dense_fog"), ("snow", "rain"), ("snow", "light_fog"),
    ("rain", "dense_fog"), ("rain", "snow"), ("rain", "light_fog"),
    ("light_fog", "dense_fog"), ("light_fog", "snow"), ("light_fog", "rain"),
]
# 每方向评估的配置（基础名）
CONFIGS = ["B1", "O1", "A8", "A3"]
# 训练天气 → 预训练版 run_name 映射（统一口径：全部为 s14 的 KITTI 预训练 + lr=1e-4 产物）
# dense_fog/snow/rain 加 `pt` 后缀（区分第一轮无预训练版），light_fog 第一轮未训故无 pt
WEATHER_SUFFIX = {
    "dense_fog": "pt",      # B1pt / O1pt / A8pt / A3pt
    "snow": "snowpt",       # B1snowpt / O1snowpt / A8snowpt / A3snowpt
    "rain": "rainpt",       # B1rainpt / ...
    "light_fog": "lightfog"  # B1lightfog / ...（无 pt）
}
# 第一轮无预训练对照组（预训练敏感性分析用，单独评估，不混入主矩阵）
CONTROLS = {
    "dense_fog": ["B1", "O1", "A8", "A3"],
    "snow": ["B1snow", "O1snow", "A3snow"],
    "rain": ["B1rain", "O1rain", "A3rain"],
}

def existing_evals():
    """读取 eval_summary.csv 已有组合"""
    done = set()
    if os.path.exists(EVAL_CSV):
        for r in csv.DictReader(open(EVAL_CSV, encoding="utf-8-sig")):
            done.add((r["exp_id"], int(r["seed"]), r["test_weather"]))
    return done

def model_exists(exp_id, seed):
    return os.path.exists(os.path.join(RUNS, f"{exp_id}_s{seed}", "best.pth"))

def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    done = existing_evals()
    todo = []
    # 主矩阵：leave-one-out 12 方向，统一预训练口径（*pt 后缀）
    for train_w, test_w in DIRECTIONS:
        suffix = WEATHER_SUFFIX[train_w]
        for cfg_base in CONFIGS:
            exp_id = f"{cfg_base}{suffix}" if suffix else cfg_base
            for seed in SEEDS:
                if (exp_id, seed, test_w) not in done and model_exists(exp_id, seed):
                    todo.append((exp_id, seed, test_w))
    # joint 模型评估 4 天气（四天气联合训练，无方向前缀）
    for test_w in ("dense_fog", "snow", "rain", "light_fog"):
        for cfg_short in ("B1", "O1", "A3"):
            exp_id = f"{cfg_short}joint"
            for seed in SEEDS:
                if (exp_id, seed, test_w) not in done and model_exists(exp_id, seed):
                    todo.append((exp_id, seed, test_w))
    # 第一轮无预训练对照组（预训练敏感性分析：同配置仅有无预训练之别）
    for train_w, exp_ids in CONTROLS.items():
        for exp_id in exp_ids:
            for test_w in ("dense_fog", "snow", "rain", "light_fog"):
                if test_w == train_w:
                    continue  # 对照组也排除同域（同域已在第一轮消融评估过）
                for seed in SEEDS:
                    if (exp_id, seed, test_w) not in done and model_exists(exp_id, seed):
                        todo.append((exp_id, seed, test_w))
    # 重型基线 HEAVY（预注册登记项目，s17 训练；未训练则 model_exists 返回 False 自动跳过）
    for test_w in ("dense_fog", "snow", "rain", "light_fog"):
        for seed in SEEDS:
            if ("HEAVY", seed, test_w) not in done and model_exists("HEAVY", seed):
                todo.append(("HEAVY", seed, test_w))
    print(f"待评估 {len(todo)} 项（已跳过 {len(done)} 项已有结果）")
    for i, (exp_id, seed, tw) in enumerate(todo):
        print(f"[{i+1}/{len(todo)}] python s08_eval.py --exp_id {exp_id} --seed {seed} --test_weather {tw}")
        # 直接调用 s08 的 main 逻辑（通过 subprocess 避免状态污染）
        import subprocess
        subprocess.run([sys.executable, os.path.join(HERE, "s08_eval.py"),
                        "--exp_id", exp_id, "--seed", str(seed),
                        "--test_weather", tw], cwd=HERE)
    print(f"\ns15 完成。共评估 {len(todo)} 项。")

if __name__ == "__main__": main()
