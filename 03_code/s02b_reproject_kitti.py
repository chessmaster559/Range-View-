# -*- coding: utf-8 -*-
"""s02b KITTI 仅重投影（修复 s02 的 raw>>16 实例id bug 后，重新投影 KITTI 11 序列）。

用法：python s02b_reproject_kitti.py
耗时约 30-60 分钟（23201 帧，GPU 投影）。
跑完后 KITTI npz 的 label 字段才是正确的语义类 id，s13 预训练才能用。
"""
import os, sys, csv
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s02_project_lidar as s02

ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DATA = os.path.join(ROOT, "01_data")
OUT = os.path.join(ROOT, "02_processed", "rangeview")

def main():
    report = []
    kroot = os.path.join(DATA, "SemanticKITTI", "sequences")
    if not os.path.exists(kroot):
        print("KITTI 原始数据目录不存在:", kroot); return
    seqs = sorted(os.listdir(kroot))
    for seq in seqs:
        sd = os.path.join(kroot, seq)
        if not os.path.isdir(sd):
            continue
        print(f"投影 kitti_{seq} ...", end=" ", flush=True)
        n, avg, flag = s02.run(sd, f"kitti_{seq}", 4, "SemanticKITTI")
        report.append(["SemanticKITTI", seq, n, f"{avg:.1%}", flag])
        print(f"{n} 帧, 有效 {avg:.1%}")
    print(f"\nKITTI 重投影完成。共 {sum(r[2] for r in report)} 帧。")
    # 快速验证标签
    import numpy as np, glob, collections
    fs = sorted(glob.glob(os.path.join(OUT, "kitti_08", "*.npz")))[:20]
    cnt = collections.Counter()
    for f in fs:
        z = np.load(f); y = z["label"]
        for v, c in zip(*np.unique(y, return_counts=True)):
            cnt[int(v)] += int(c)
    has_road = cnt.get(40, 0) > 0
    print(f"验证 kitti_08: 含 road(40)={has_road} ({cnt.get(40,0)} 像素), "
          f"top5={dict(cnt.most_common(5))}")
    if has_road:
        print("✓ 标签修复成功，可以跑 s13 预训练")
    else:
        print("✗ 标签仍异常，检查原始 .label 文件格式")

if __name__ == "__main__":
    main()
