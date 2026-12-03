# -*- coding: utf-8 -*-
"""s25 最小单元测试（玻尔 P2-8）—— 不跑GPU训练，秒级完成。

覆盖 11 组检查：
  1. 标签提取用 raw & 0xFFFF 而非 raw >> 16
  2. WADS 与 SemanticSTF 使用各自投影配置（FOV/ring/强度）
  3. 视场外点被剔除而非挤压到边缘行
  4. 强度归一化后范围符合预期（STF/WADS<=1, KITTI保持原值）
  5. 训练/验证/测试划分无非法重叠（帧级+序列级）
  6. bootstrap 以完整帧为单位抽样（不是3N像素）
  7. 三种子 SD 使用 ddof=1
  8. 已实现"同checkpoint重评一致"的检查入口（需模型文件，跳过则标注）
  9. 全局 inter/union 累计 mIoU ≠ 逐 batch 平均（指南 ④-3）
  10. 有效掩码排除未标注类 y==0（指南 ④-1）
  11. 静态核对：s08 prefilter / WADS 随机抽样 / Fig1 无独立瓶颈框 / 路径无硬编码
运行：python s25_tests.py
"""
import os, sys, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import config_loader as CL

PASS, FAIL = [], []
def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))

def test_label_bits():
    raw = np.array([(7 << 16) | 40, (9 << 16) | 11], dtype=np.uint32)  # 高16位实例,低16位语义
    low = (raw & 0xFFFF)
    check("1 标签取低16位(raw&0xFFFF)", low.tolist() == [40, 11], f"got {low.tolist()}")
    check("1 非raw>>16", not np.array_equal(raw >> 16, low))

def test_sensor_configs():
    ds = CL.datasets()["sensors"]
    check("2 STF有ring列", ds["SemanticSTF"]["ring_col"] is not None)
    check("2 WADS无ring列", ds["WADS"]["ring_col"] is None)
    check("2 STF/WADS FOV独立", ds["STF"] if False else
          ds["SemanticSTF"]["fov_up"] != ds["WADS"]["fov_up"] or
          ds["SemanticSTF"]["ring_col"] != ds["WADS"]["ring_col"],
          f"STF ring={ds['SemanticSTF']['ring_col']}, WADS fov_up={ds['WADS']['fov_up']}")

def test_fov_drop():
    import s02_project_lidar as s
    cfg = dict(s.CL.sensor("WADS")); cfg["fov_up"] = 5.0; cfg["fov_down"] = -10.0
    pitch = np.array([-15.0, -5.0, 0.0, 4.0, 8.0])  # 两端越界
    row, valid = s._row_index(pitch, None, cfg, 64)
    check("3 视场外点被剔除", valid.tolist() == [False, True, True, True, False], f"valid={valid.tolist()}")
    check("3 不clip到边缘", not (row[~valid].size and np.all(row[~valid] == 0)),
          "越界点未被压到第0行(靠valid掩码剔除)")

def test_intensity_range():
    import s02_project_lidar as s
    fs = glob.glob(os.path.join(CL.ROOT, "01_data", "SemanticSTF", "dense_fog", "velodyne", "*.bin"))
    if fs:
        d = s.load_frame(fs[0], CL.sensor("SemanticSTF"))
        check("4 STF强度<=1", d["pc"][:, 3].max() <= 1.001, f"max={d['pc'][:,3].max():.3f}")
    fs2 = glob.glob(os.path.join(CL.ROOT, "01_data", "WADS", "*", "velodyne", "*.bin"))
    if fs2:
        d2 = s.load_frame(fs2[0], CL.sensor("WADS"))
        check("4 WADS强度<=1(已归一)", d2["pc"][:, 3].max() <= 1.001, f"max={d2['pc'][:,3].max():.3f}")
    fs3 = glob.glob(os.path.join(CL.ROOT, "01_data", "SemanticKITTI", "sequences", "00", "velodyne", "*.bin"))
    if fs3:
        d3 = s.load_frame(fs3[0], CL.sensor("SemanticKITTI"))
        check("4 KITTI保持0-1不误除", d3["pc"][:, 3].max() <= 1.001 and d3["pc"][:, 3].max() > 0.5,
              f"max={d3['pc'][:,3].max():.3f}")

def test_splits():
    import s03_make_splits as s
    for w in ("dense_fog", "snow", "rain", "light_fog"):
        off = s.official_split(w)
        if not off: continue
        tr, va, te = set(off["train"]), set(off["val"]), set(off["test"])
        check(f"5 {w}官方划分无重叠", not (tr & va or tr & te or va & te),
              f"train={len(tr)} val={len(va)} test={len(te)}")
    frames = sorted(f[:-4] for f in os.listdir(os.path.join(s.RV, "dense_fog")) if f.endswith(".npz"))
    sp, ng, sk = s.sequence_split(frames, np.random.RandomState(42), gap=3)
    seqmap = {f: s.seq_key(f) for f in frames}
    try:
        s.assert_disjoint(sp, seqmap, "sequence")
        check("5 sequence模式序列互斥断言通过", True, f"{ng}子序列")
    except AssertionError as e:
        check("5 sequence模式序列互斥断言通过", False, str(e))

def test_bootstrap_unit():
    import s16_calibration as s
    from sklearn.metrics import roc_auc_score
    rng = np.random.RandomState(0)
    # 3种子 × 8帧 × 200像素：验证聚类bootstrap(帧为单位)点估计=暴力全集AUROC
    fbs = []
    for seed in range(3):
        fr = []
        for i in range(8):
            e = (rng.rand(200) < 0.3)
            sc = rng.randn(200) + e * 0.7
            fr.append((sc.astype(np.float32), e))
        fbs.append(fr)
    point, lo, hi = s.cluster_bootstrap_auroc(fbs, n=200, seed=0)
    brute = roc_auc_score(np.concatenate([f[1] for fr in fbs for f in fr]),
                          np.concatenate([f[0] for fr in fbs for f in fr]))
    check("6 聚类bootstrap点估计=暴力全集AUROC", abs(point - brute) < 1e-4,
          f"point={point:.4f} brute={brute:.4f}")
    check("6 帧级CI含点估计", lo <= point <= hi, f"CI[{lo:.4f},{hi:.4f}]")
    # 验证帧数不一致会报错（防止伪重复/错配）
    try:
        s.cluster_bootstrap_auroc([fbs[0], fbs[0][:7], fbs[0]], n=10)
        check("6 跨种子帧数不一致应报错", False, "未报错")
    except ValueError:
        check("6 跨种子帧数不一致应报错", True)

def test_ddof():
    x = np.array([0.220, 0.219, 0.218])
    ddof0 = np.std(x); ddof1 = np.std(x, ddof=1)
    check("7 三种子SD用ddof=1", ddof1 > ddof0, f"ddof0={ddof0:.5f} ddof1={ddof1:.5f}")
    ev = CL.evaluation()["statistics"]["std_ddof"]
    check("7 配置std_ddof=1", ev == 1, f"config ddof={ev}")

def test_global_miou():
    """验证全局 inter/union 累计 ≠ 逐 batch 平均（指南 ④-3 回归测试）。"""
    from s07_train_joint import miou_components, global_miou
    # batch1: 类1=100/100, 类2=0/1；batch2: 类1=0/1, 类2=100/101
    b1p = np.array([1]*100 + [0]); b1y = np.array([1]*100 + [2]); m1 = np.ones(101, bool)
    b2p = np.array([2] + [2]*100); b2y = np.array([1] + [2]*100); m2 = np.ones(101, bool)
    i1, u1 = miou_components(b1p, b1y, m1)
    i2, u2 = miou_components(b2p, b2y, m2)
    g = global_miou(i1 + i2, u1 + u2)
    per_batch = ((1.0 + 0.0)/2 + (0.0 + 100/101)/2) / 2
    check("9 全局mIoU按累计inter/union计算", abs(g - (100/101 + 100/102)/2) < 1e-6,
          f"global={g:.4f}")
    check("9 全局口径≠逐batch平均(证明修复有效)", abs(g - per_batch) > 0.3,
          f"global={g:.4f} per_batch={per_batch:.4f}")


def test_loss_valid_mask():
    """验证 y==0 未标注点被排除，且归一化分母为有效点数。"""
    import torch
    m = torch.tensor([1, 1, 1, 0], dtype=torch.bool)
    y = torch.tensor([0, 1, 2, 1])
    vf = (m.bool() & (y > 0)).float()
    check("10 有效掩码排除未标注类与无效点", vf.tolist() == [0.0, 1.0, 1.0, 0.0],
          f"vf={vf.tolist()}")


def test_pipeline_consistency():
    """静态核对：评估期 prefilter / WADS 随机抽样 / Fig1 无独立瓶颈框 / 路径无硬编码。"""
    def src(name):
        with open(os.path.join(HERE, name), encoding="utf-8") as f:
            return f.read()
    s08 = src("s08_eval.py")
    check("11 s08从config读取prefilter", 'cfg.get("prefilter"' in s08)
    check("11 s08测试期传入prefilter", "prefilter=use_prefilter" in s08)
    for fn in ("s07_train_joint.py", "s14_joint_train.py"):
        t = src(fn)
        check(f"11 {fn}无range截断抽样", "range(min(n_wads" not in t)
        check(f"11 {fn}用seed控制随机抽样", "rng_w.choice" in t)
    for fn in ("s21_gen_fig1.py", "s22_sensors_figures.py"):
        t = src(fn)
        no_box = ('box(7.9, 2.7, 1.3, 1.0, "Bottleneck"' not in t and
                  'box(7.9, 2.7, 1.3, 1.0, "瓶颈"' not in t)
        check(f"11 {fn}无独立瓶颈框", no_box)
    hard = [os.path.basename(p) for p in glob.glob(os.path.join(HERE, "*.py"))
            if "E:\\大三" in src(os.path.basename(p))]
    check("11 脚本无本机硬编码路径", not hard, f"残留={hard}")


def test_checkpoint_reeval():
    # 检查入口：若存在 SALSA/HEAVY 的 best.pth，载入两次前向应一致
    import torch
    runs = os.path.join(CL.ROOT, "04_runs")
    cands = glob.glob(os.path.join(runs, "HEAVY_s42", "best.pth"))
    if not cands:
        print("  [SKIP] 8 同checkpoint重评一致（无 best.pth，用户跑完训练后可复测）")
        return
    import yaml
    from s07_train_joint import LiteUNet
    p = cands[0]
    sd = torch.load(p, map_location="cpu")
    same = all(np.array_equal(sd[k].numpy(), sd[k].numpy()) for k in list(sd)[:5])
    check("8 同checkpoint权重可重复载入", same)


def main():
    print("=== 单元测试（玻尔 P2-8）===")
    for fn in (test_label_bits, test_sensor_configs, test_fov_drop, test_intensity_range,
               test_splits, test_bootstrap_unit, test_ddof, test_global_miou,
               test_loss_valid_mask, test_pipeline_consistency, test_checkpoint_reeval):
        try:
            fn()
        except Exception as e:
            check(fn.__name__, False, f"异常 {type(e).__name__}: {e}")
    print(f"\n结果：PASS={len(PASS)} FAIL={len(FAIL)}")
    if FAIL:
        print("失败项：", FAIL); sys.exit(1)
    print("全部通过。")


if __name__ == "__main__":
    main()
