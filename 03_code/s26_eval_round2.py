# -*- coding: utf-8 -*-
"""第二轮最终 18 个 run 的测试集评估（每组合只评一次）。

【为什么不用 s15】s15 的 existing_evals() 会认为旧权重时代的 63 条结果已完成而跳过；
且 s15 还会评估 A8pt/B1snowpt 等本轮未重训的旧模型，混入不同口径。
本脚本只评 2026-12-01/12-02 重训完成的 18 个 run，共 63 个 (配置, 种子, 测试天气) 组合。

前置：06_archive/stale_eval_20261202/README.md 所述的旧结果已归档（已完成）。
调用 s08_eval.py 逐条评估；s08 自己负责 upsert 去重和逐帧 npy 落盘。

用法：python s26_eval_round2.py
"""
import os, sys, csv, json, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
RUNS = os.path.join(ROOT, "04_runs")
EVAL = os.path.join(ROOT, "05_results", "eval_summary.csv")
FI = os.path.join(ROOT, "05_results", "frame_ious")
RUNS18 = [f"{c}_s{s}" for c in ("O1joint", "B1joint", "A3joint", "B1pt", "O1pt", "O1lightfog")
          for s in (42, 123, 2024)]


def test_weathers(run):
    if "joint" in run:
        return ("dense_fog", "snow", "rain", "light_fog")
    if "lightfog" in run:
        return ("dense_fog", "snow", "rain")
    return ("snow", "rain", "light_fog")


def existing():
    seen = set()
    if os.path.exists(EVAL):
        for r in csv.DictReader(open(EVAL, encoding="utf-8-sig")):
            seen.add((r["exp_id"], int(r["seed"]), r["test_weather"], r.get("suffix", "")))
    return seen


def main():
    todo = []
    problems = []
    for run in RUNS18:
        exp, seed = run.rsplit("_s", 1)
        seed = int(seed)
        rd = os.path.join(RUNS, run)
        if not os.path.exists(os.path.join(rd, "best.pth")):
            problems.append(f"{run}: 缺 best.pth")
            continue
        if not os.path.exists(os.path.join(rd, "run_signature.json")):
            problems.append(f"{run}: 缺 run_signature.json（旧口径，不得评估）")
            continue
        for w in test_weathers(run):
            todo.append((exp, seed, w))
    if problems:
        print("前置检查失败，终止：\n" + "\n".join(problems))
        return 1

    done = existing()
    pending = [x for x in todo if (x[0], x[1], x[2], "") not in done]
    print(f"目标 {len(todo)} 组合；主表已有 {len(todo)-len(pending)} 条；待评 {len(pending)} 条")
    if len(todo) != 63:
        print(f"目标组合数应为 63，实际 {len(todo)}，终止")
        return 1

    t0 = time.time()
    logp = os.path.join(ROOT, "05_results", "eval_round2_log.txt")
    log = open(logp, "a", encoding="utf-8")
    for i, (exp, seed, w) in enumerate(pending, 1):
        cmd = [sys.executable, os.path.join(HERE, "s08_eval.py"),
               "--exp_id", exp, "--seed", str(seed), "--test_weather", w]
        print(f"[{i}/{len(pending)}] {' '.join(cmd[1:])}", flush=True)
        r = subprocess.run(cmd, cwd=HERE)
        if r.returncode != 0:
            log.write(f"FAIL {exp} {seed} {w} rc={r.returncode}\n"); log.flush()
            print(f"  评估失败，详情见上方输出；已记录到 {logp}")
            return 1
        log.write(f"OK {exp} {seed} {w}\n"); log.flush()

    # 结束校验：63 组合须各有且仅有一行主表记录 + 一个逐帧文件
    after = existing()
    miss = [x for x in todo if (x[0], x[1], x[2], "") not in after]
    npy_miss = [x for x in todo if not os.path.exists(
        os.path.join(FI, f"{x[0]}_s{x[1]}_{x[2]}.npy"))]
    print(f"\n完成，用时 {(time.time()-t0)/60:.1f} 分钟")
    print(f"主表缺失 {len(miss)} 条；逐帧文件缺失 {len(npy_miss)} 个")
    if miss or npy_miss:
        print("校验未通过，请检查后重跑缺失项（s08 按主键 upsert，不会产生重复行）")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
