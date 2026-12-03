# -*- coding: utf-8 -*-
"""s11 反向组合训练队列（雪/雨训练 → 浓雾测试），对应操作流程 3.13 表5 反向组合。

协议说明（与正向实验严格对称）：
  - 6 个配置 × 3 种子(42/123/2024) = 18 次训练，约 4.5 小时：
      B1snow / B1rain  —— 官方基线，单任务分割，用本天气 val 做模型选择
      O1snow / O1rain  —— 本文完整方法（不确定性头+加权+WADS 2:1 混合，λ1=0.5 冻结值）
      A3snow / A3rain  —— 本文 + 区块式天气仿真增强
  - 模型选择：train_one 的验证集自动跟随训练天气（snow val / rain val），
    与正向"选择只用同天气 val、测试集只评一次"的纪律对称，无 WADS 泄漏。
  - 命名用 B1snow 等，避免覆盖正向实验的 04_runs 目录。
  - 超参数取自冻结配置（λ1=0.5、WADS 2:1），与 O1/A3 正向 run 完全一致。

用法（二选一）：
  1. PyCharm 打开本文件，点绿色运行按钮 → 每次自动执行队列中的下一个任务
  2. Terminal 一次性跑完剩余队列：python s11_reverse_combos.py --all
跑完 18 个任务后，再用 s08 做评估（命令见操作流程 3.13，主代理会提供）。
"""
import os
import sys
import csv
import json
import shutil
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RUNS = os.path.join(ROOT, "04_runs")
PROG = os.path.join(HERE, ".progress_s11.json")

# (运行名, 训练天气, train_one 关键字参数)
# O1/A3 的参数与正向 O1_s42/A3_s42 的 config.yaml 逐项一致
O1_KW = dict(lambda1=0.5, use_denoise_head=False, use_uncertainty_head=True,
             use_conf_weight=True, use_pseudo=False, use_wads=True,
             wads_ratio=2.0 / 3.0)
A3_KW = dict(O1_KW, sim_aug=True)
B1_KW = dict(use_denoise_head=False, use_conf_weight=False,
             use_pseudo=False, use_wads=False)

JOBS = []
for seed in (42, 123, 2024):
    JOBS.append(("B1snow", "snow", seed, B1_KW))
JOBS += [("B1rain", "rain", seed, B1_KW) for seed in (42, 123, 2024)]
JOBS += [("O1snow", "snow", seed, O1_KW) for seed in (42, 123, 2024)]
JOBS += [("O1rain", "rain", seed, O1_KW) for seed in (42, 123, 2024)]
JOBS += [("A3snow", "snow", seed, A3_KW) for seed in (42, 123, 2024)]
JOBS += [("A3rain", "rain", seed, A3_KW) for seed in (42, 123, 2024)]


def load_progress():
    if os.path.exists(PROG):
        return json.load(open(PROG, encoding="utf-8")).get("next", 0)
    return 0


def save_progress(n):
    json.dump({"next": n}, open(PROG, "w", encoding="utf-8"))


def summary(name, seed):
    p = os.path.join(RUNS, "%s_s%d" % (name, seed), "log.csv")
    try:
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        best = max(float(r["val_miou"]) for r in rows)
        print("[汇总] %s_s%d: epochs=%d, best val_mIoU=%.4f" % (name, seed, len(rows), best))
    except Exception as e:
        print("[汇总] %s_s%d: log 读取失败 %s" % (name, seed, e))


def run_one(idx, use_subprocess=False):
    name, weather, seed, kw = JOBS[idx]
    d = os.path.join(RUNS, "%s_s%d" % (name, seed))
    if os.path.isdir(d):
        shutil.rmtree(d)
        print("[清理] 已删除旧目录 %s_s%d" % (name, seed))
    print("\n==== 队列进度 %d/%d：训练 %s（train_weather=%s, seed=%d）===="
          % (idx + 1, len(JOBS), name, weather, seed))
    if use_subprocess:
        cmd = [sys.executable, os.path.join(HERE, "s11_reverse_combos.py"),
               "--one", str(idx)]
        rc = subprocess.run(cmd, cwd=HERE).returncode
    else:
        rc = _train(idx)
    if rc != 0:
        print("[失败] %s seed=%d 退出码=%d，已停止。请把报错发给助手。" % (name, seed, rc))
        return False
    summary(name, seed)
    nxt = idx + 1
    save_progress(nxt)
    if nxt < len(JOBS):
        # 每完成一个配置的 3 个种子给一次核对提示
        if nxt % 3 == 0 or nxt == len(JOBS):
            print("【检查点】%s 的 3 个种子已完成（%d/%d），建议叫助手核对结果后再继续。"
                  % (name, nxt, len(JOBS)))
    else:
        print("\n全部 18 个反向组合训练完成 OK —— 请叫助手核对，然后做 s08 评估。")
    return True


def _train(idx):
    """在本进程内直接调用 train_one（绿色按钮模式）。"""
    name, weather, seed, kw = JOBS[idx]
    sys.path.insert(0, HERE)
    import s07_train_joint as s07
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    s07.train_one(exp_id=name, seed=seed, train_weather=weather, **kw)
    return 0


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    os.chdir(HERE)
    argv = sys.argv[1:]
    if "--one" in argv:                 # 子进程模式（--all 用）
        idx = int(argv[argv.index("--one") + 1])
        sys.exit(_train(idx))
    if "--all" in argv:                 # 一次性跑完剩余队列
        start = load_progress()
        for i in range(start, len(JOBS)):
            ok = run_one(i, use_subprocess=True)
            if not ok:
                sys.exit(1)
        sys.exit(0)
    # 默认（绿色按钮/无参数）：执行下一个任务
    nxt = load_progress()
    if nxt >= len(JOBS):
        print("队列已完成 18/18，无需再跑。评估命令见操作流程 3.13 / 询问助手。")
        return
    run_one(nxt)


if __name__ == "__main__":
    main()
