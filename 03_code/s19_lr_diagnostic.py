# -*- coding: utf-8 -*-
"""s19 学习率诊断性复跑（POST-HOC 探索性实验，冻结协议之外）。

【性质声明 —— 学术诚信关键】
本脚本在预注册第二轮（s13-s16，lr=1e-4）全部完成并封箱之后，由审稿意见触发的
post-hoc 探索性诊断，**不属于预注册实验，不参与 Go/No-Go 判定**。
- Go/No-Go 判定维持原样（No-Go：O1<B1，预训练无增益），不受本实验结果影响。
- 本实验的目的：检验第二轮"预训练无增益"是否由 lr=1e-4 欠拟合所致（混杂因素排查），
  而非重新判定预训练有效性。
- 已记入「12 异常记录」台账（2026-11-27 两条）。
- 结果无论正负均如实报告：若 B1ptlr@1e-3 恢复 ≥0.239 → 说明预训练管线健康，
  第二轮阴性源于微调学习率；若仍 <0.219 → 阴性结论在两种学习率下复现。

【实验内容】
以 lr=1e-3（与第一轮相同）复跑第二轮两个关键配置：
  B1ptlr —— dense_fog 单天气 + KITTI 预训练 + B1 配置 + lr=1e-3
  O1ptlr —— dense_fog 单天气 + KITTI 预训练 + O1 配置 + lr=1e-3
各 3 种子（42/123/2024），共 6 次训练。命名加 lr 后缀，绝不覆盖原 B1pt/O1pt 结果。

训练复用 s14 的 train_v2（临时覆盖 s14.LR_FT=1e-3），保证除学习率外所有口径一致。
训练完成后需手动评估浓雾测试集（见本文件末尾用法），检验 sanity 门（≥0.239）。

GPU 加速沿用 s14：batch=32 + num_workers=4 + AMP + pin_memory。
【2026-11-30 GPT ④-4 变量差异披露】第一轮 s14 最初以 batch=4 运行，后为加速改为 32；
本诊断与当前 s14 一致为 batch=32。若与第一轮结果对照，必须在台账注明 batch 差异，
不得将 batch 变化归因于学习率效应。
用法：python s19_lr_diagnostic.py --all  或 PyCharm 绿色按钮逐任务
"""
import os, sys, argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s14_joint_train as s14

SEEDS = (42, 123, 2024)
LR_DIAG = 1e-3  # 诊断用学习率（与第一轮一致；第二轮原为 1e-4）

# 复用 s14 的配置定义（B1_KW / O1_KW），只改学习率与命名
JOBS = []
for seed in SEEDS:
    JOBS.append(("B1ptlr", "single", ["dense_fog"], s14.B1_KW, seed))
for seed in SEEDS:
    JOBS.append(("O1ptlr", "single", ["dense_fog"], s14.O1_KW, seed))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="连续跑完6个诊断任务")
    ap.add_argument("--idx", type=int, default=-1, help="只跑指定索引（0-5），绿色按钮逐任务用")
    args = ap.parse_args()

    # 关键：临时覆盖 s14 的全局学习率，train_v2 内 opt 和 config 都读 s14.LR_FT
    s14.LR_FT = LR_DIAG
    print("=" * 70)
    print("【POST-HOC 探索性诊断】lr=1e-3 复跑，冻结协议外，不改 Go/No-Go 判定")
    print("=" * 70)
    print(f"诊断学习率: {LR_DIAG}（第二轮原值 1e-4；第一轮 1e-3）")
    print(f"任务数: {len(JOBS)}（B1ptlr×3 + O1ptlr×3）")

    indices = range(len(JOBS)) if args.all else ([args.idx] if args.idx >= 0 else [0])
    for i in indices:
        name, mode, weathers, kw, seed = JOBS[i]
        print(f"\n[{i+1}/{len(JOBS)}] 训练 {name}_s{seed} (lr={LR_DIAG})")
        s14.train_v2(name, seed, mode, weathers, kw)

    print("\n" + "=" * 70)
    print("训练完成。下一步：手动评估浓雾测试集（检验 sanity 门 ≥0.239）：")
    print("  python s08_eval.py --exp_id B1ptlr --seed 42 --test_weather dense_fog")
    print("  python s08_eval.py --exp_id B1ptlr --seed 123 --test_weather dense_fog")
    print("  python s08_eval.py --exp_id B1ptlr --seed 2024 --test_weather dense_fog")
    print("  （O1ptlr 同理）")
    print("注意：s08 会把结果追加到 eval_summary.csv，评估前请确认这些属于 post-hoc 诊断，")
    print("      汇总/绘图时用 exp_id 后缀 lr 单独筛选，不混入第二轮主矩阵。")
    print("=" * 70)


if __name__ == "__main__":
    main()
