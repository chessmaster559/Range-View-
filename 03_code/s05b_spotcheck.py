# -*- coding: utf-8 -*-
"""s05b 伪标签人工抽检辅助（对应操作流程 3.4 节②）。

三个子命令：
  python s05b_spotcheck.py make_plan    # 分层抽 200 帧(每天气50)×50点,生成计划
  python s05b_spotcheck.py judge        # 逐帧可视化+人工判定(可中断续评)
  python s05b_spotcheck.py stats        # 汇总准确率,输出 Go/No-Go 与填表值

判定约定（抽的 50 点全部是伪标签判为噪声的点）：
  y = 你也认为是噪声   → 伪标签判对
  n = 你认为是正常点   → 伪标签判错
"""
import os
import json
import csv
import sys
import argparse
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RV = os.path.join(ROOT, "02_processed", "rangeview")
PL = os.path.join(ROOT, "02_processed", "pseudolabel")
OUT = os.path.join(ROOT, "05_results")
PLAN = os.path.join(OUT, "spotcheck_plan.json")
JUDG = os.path.join(OUT, "spotcheck_judgments.csv")

WEATHERS = ["dense_fog", "light_fog", "rain", "snow"]
WN = {"dense_fog": "浓雾", "light_fog": "轻雾", "rain": "雨", "snow": "雪"}
H, W = 64, 2048
FOV_UP, FOV_DOWN = 3.0, -25.0
PTS_PER_FRAME = 50


def make_plan(n_per_weather=50, seed=42, tag=""):
    """分层随机抽帧,每帧随机抽 50 个伪噪声像素(种子可复现)。"""
    rng = np.random.RandomState(seed)
    plan = []
    for w in WEATHERS:
        wdir = os.path.join(RV, w)
        files = sorted(f[:-4] for f in os.listdir(wdir) if f.endswith(".npz"))
        k_n = min(n_per_weather, len(files))
        pick = rng.choice(len(files), size=k_n, replace=False)
        for k in sorted(pick):
            name = files[k]
            z = np.load(os.path.join(wdir, name + ".npz"))
            noise = np.load(os.path.join(PL, name + ".npz"))["noise"]
            mask = z["mask"]
            pts = np.argwhere((noise > 0) & mask)
            n_all = len(pts)
            if n_all == 0:
                sel = []
            elif n_all <= PTS_PER_FRAME:
                sel = pts.tolist()
            else:
                idx = rng.choice(n_all, size=PTS_PER_FRAME, replace=False)
                sel = pts[idx].tolist()
            plan.append({"weather": w, "file": name, "total_noise": int(n_all),
                         "points": [[int(r), int(c)] for r, c in sel]})
    for i, p in enumerate(plan):
        p["fid"] = ("F%03d" if not tag else "R%03d") % (i + 1)
    plan_path = PLAN if not tag else os.path.join(OUT, "spotcheck_recheck_plan.json")
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False)
    judg_path = JUDG if not tag else os.path.join(OUT, "spotcheck_recheck_judgments.csv")
    if not os.path.exists(judg_path):
        with open(judg_path, "w", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow(["fid", "file", "weather", "judgments", "n_points"])
    print("计划已生成 →", plan_path)
    print("共 %d 帧,总点数 %d" % (len(plan), sum(len(p["points"]) for p in plan)))
    if any(len(p["points"]) < PTS_PER_FRAME for p in plan):
        bad = [(p["fid"], len(p["points"])) for p in plan if len(p["points"]) < PTS_PER_FRAME]
        print("注意,以下帧伪噪声点不足 50:", bad)


def load_frame(w, name):
    return np.load(os.path.join(RV, w, name + ".npz"))


def to_xyz(rng_img, mask):
    """按 s02 同款几何反投影(可视化用近似)。"""
    rows = np.arange(H)[:, None].repeat(W, 1)
    pitch = np.deg2rad((1 - rows / H) * (FOV_UP - FOV_DOWN) + FOV_DOWN)
    cols = np.arange(W)[None, :].repeat(H, 0)
    yaw = (cols + 0.5) / W * 2 * np.pi - np.pi
    d = rng_img
    x = d * np.cos(pitch) * np.cos(yaw)
    y = -d * np.cos(pitch) * np.sin(yaw)
    z = d * np.sin(pitch)
    xyz = np.stack([x, y, z], -1).reshape(-1, 3)
    m = mask.reshape(-1)
    return xyz[m], m


def show_frame(p):
    """matplotlib 双视图:上=整幅距离图(伪噪声红点、抽检点黄圈),下=50个15x15邻域裁片。"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    z = load_frame(p["weather"], p["file"])
    rng, mask = z["range"], z["mask"]
    noise = (np.load(os.path.join(PL, p["file"] + ".npz"))["noise"] > 0) & mask
    pts = p["points"]
    fig = plt.figure(figsize=(15, 9), dpi=100)
    fig.suptitle("%s  %s(%s)  伪噪声共%d  抽检%d点  红点=伪噪声  黄圈=本次待判"
                 % (p["fid"], p["file"], WN[p["weather"]],
                    int(noise.sum()), len(pts)), fontsize=11)
    ax1 = fig.add_subplot(2, 1, 1)
    disp = np.ma.masked_where(~mask, rng)
    ax1.imshow(disp, cmap="viridis", aspect="auto")
    ny, nx = np.where(noise)
    ax1.scatter(nx, ny, s=1.5, c="red", label="伪噪声")
    if pts:
        py = [q[0] for q in pts]
        px = [q[1] for q in pts]
        ax1.scatter(px, py, s=60, facecolors="none", edgecolors="yellow", linewidths=1.2)
    ax1.set_xlim(0, W)
    ax1.set_ylim(H, 0)
    # 下半:裁片马赛克(每点两幅:距离 | 强度)
    K = 15
    half = K // 2
    inten = z["intensity"].astype(np.float64).copy()
    iv = inten[mask]
    if iv.size:
        lo_i, hi_i = np.percentile(iv, [1, 99])
        inten = np.clip((inten - lo_i) / max(hi_i - lo_i, 1e-6), 0, 1)
    inten[~mask] = np.nan
    rng_n = rng.astype(np.float64).copy()
    rv_ = rng_n[mask]
    if rv_.size:
        lo_r, hi_r = np.percentile(rv_, [1, 99])
        rng_n = np.clip((rng_n - lo_r) / max(hi_r - lo_r, 1e-6), 0, 1)
    rng_n[~mask] = np.nan
    pts = p["points"]
    n = len(pts)
    pairs_per_row = 5
    rows_n = int(np.ceil(n / pairs_per_row)) if n else 1
    ax2 = fig.add_subplot(2, 1, 2)
    ax2.set_xlim(0, pairs_per_row * (2 * K + 6) + 2)
    ax2.set_ylim(0, rows_n * (K + 5))
    ax2.invert_yaxis()
    ax2.axis("off")
    PW = 2 * K + 6  # 一对裁片的宽度
    for i, (r, c) in enumerate(pts):
        r0, c0 = r - half, c - half
        crng = np.full((K, K), np.nan)
        cint = np.full((K, K), np.nan)
        rr0, rr1 = max(0, r0), min(H, r0 + K)
        cc0, cc1 = max(0, c0), min(W, c0 + K)
        if rr1 > rr0 and cc1 > cc0:
            crng[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = rng_n[rr0:rr1, cc0:cc1]
            cint[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = inten[rr0:rr1, cc0:cc1]
        ox = (i % pairs_per_row) * PW + 2
        oy = (i // pairs_per_row) * (K + 5) + 4
        ax2.text(ox + K, oy - 1.5, str(i + 1), ha="center", fontsize=8,
                 color="black", fontweight="bold")
        ax2.imshow(crng, cmap="viridis", extent=[ox, ox + K, oy + K, oy])
        ax2.imshow(cint, cmap="magma", extent=[ox + K + 2, ox + 2 * K + 2, oy + K, oy])
        for dx in (0, K + 2):
            ax2.add_patch(plt.Rectangle((ox + dx + half - 2, oy + half - 2), 4, 4,
                                        fill=False, edgecolor="red", linewidth=1.2))
    ax2.text(2, rows_n * (K + 5) - 2, fontsize=9, color="#5F5E5A",
             s="每点左=距离 右=强度(magma,暗红=强度低) 红框=待判点")
    plt.tight_layout()
    plt.show(block=True)


def show_frame_3d(p):
    """open3d 3D 视图:灰=全部点,红=伪噪声,黄=抽检点(更大)。关窗后回控制台输入。"""
    import open3d as o3d
    z = load_frame(p["weather"], p["file"])
    xyz, _ = to_xyz(z["range"].astype(np.float64), z["mask"])
    noise_flat = ((np.load(os.path.join(PL, p["file"] + ".npz"))["noise"] > 0) & z["mask"]).reshape(-1)
    all_pcd = o3d.geometry.PointCloud()
    all_pcd.points = o3d.utility.Vector3dVector(xyz)
    all_pcd.paint_uniform_color([0.75, 0.75, 0.75])
    geoms = [all_pcd]
    if noise_flat.any():
        nz = o3d.geometry.PointCloud()
        nz.points = o3d.utility.Vector3dVector(xyz[noise_flat])
        nz.paint_uniform_color([1, 0, 0])
        geoms.append(nz)
    pset = set((r, c) for r, c in p["points"])
    ys, xs = np.where(z["mask"])
    sel_idx = [i for i, (yy, xx) in enumerate(zip(ys, xs)) if (int(yy), int(xx)) in pset]
    if sel_idx:
        sel = o3d.geometry.PointCloud()
        sel.points = o3d.utility.Vector3dVector(xyz[sel_idx])
        sel.paint_uniform_color([1, 1, 0])
        geoms.append(sel)
    print("3D 视图:灰=点云 红=伪噪声 黄=待判点(可旋转/缩放)。关闭窗口后回来输入判定。")
    o3d.visualization.draw_geometries(geoms, width=1100, height=750)


def judge(only_fid=None, use3d=False):
    with open(PLAN, encoding="utf-8") as f:
        plan = json.load(f)
    done = {}
    if os.path.exists(JUDG):
        with open(JUDG, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                done[r["fid"]] = r
    todo = [p for p in plan if p["fid"] not in done
            and (only_fid is None or p["fid"] == only_fid)]
    print("已完成 %d 帧,待评 %d 帧(命令: 50个y/n字符 | a=全部是噪声 | x=全部不是 | s=跳过 | q=退出)" %
          (len(done), len(todo)))
    for p in todo:
        print("\n=== %s  %s(%s)  抽检%d点 ===" % (p["fid"], p["file"], WN[p["weather"]], len(p["points"])))
        if use3d:
            show_frame_3d(p)
        else:
            show_frame(p)
        while True:
            s = input("判定[%s]:" % p["fid"]).strip().lower()
            if s == "q":
                print("已退出,进度已保存。")
                return
            if s == "s":
                break
            if s == "a":
                js = "y" * len(p["points"])
            elif s == "x":
                js = "n" * len(p["points"])
            elif len(s) == len(p["points"]) and set(s) <= {"y", "n"}:
                js = s
            else:
                print("输入长度须为 %d 且只含 y/n,或 a/x/s/q" % len(p["points"]))
                continue
            with open(JUDG, "a", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow([p["fid"], p["file"], p["weather"], js, len(js)])
            print("已记录:是噪声 %d / %d" % (js.count("y"), len(js)))
            break


def stats():
    with open(PLAN, encoding="utf-8") as f:
        plan = {p["fid"]: p for p in json.load(f)}
    if not os.path.exists(JUDG):
        print("尚无判定记录,先运行 judge")
        return
    with open(JUDG, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    tot = ok = 0
    per_w = {}
    lines = []
    for r in rows:
        n = len(r["judgments"])
        k = r["judgments"].count("y")
        tot += n
        ok += k
        w = per_w.setdefault(r["weather"], [0, 0])
        w[0] += n
        w[1] += k
        lines.append((r["fid"], WN[r["weather"]], r["file"], n, k, k / n if n else 0))
    print("=== 抽检进度: %d/%d 帧, %d/%d 点 ===" % (len(rows), len(plan), tot, sum(len(p["points"]) for p in plan.values())))
    for w, (n, k) in per_w.items():
        print("  %-6s 准确率 %.3f (%d/%d点)" % (WN[w], k / n if n else 0, k, n))
    acc = ok / tot if tot else 0
    print("总准确率 %.3f → %s (阈值 0.80)" % (acc, "Go 按原计划" if acc >= 0.80 else "No-Go 触发降级:去噪头改不确定性预测头"))
    print("\n填表值(「8 伪标签抽检」D=伪标签判噪声数 E=人工判噪声 F=一致数):")
    print("fid,天气,帧文件,抽检点数D,人工判噪声E,一致数F,准确率")
    for fid, w, fn, n, k, a in lines:
        # 【2026-11-30 GPT NEW-5】F=一致数应为 k，旧版误印总点数 n
        print("%s,%s,%s,%d,%d,%d,%.3f" % (fid, w, fn, n, k, k, a))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make_plan", "judge", "stats"])
    ap.add_argument("--fid", default=None, help="只评指定帧,如 F001")
    ap.add_argument("--o3d", action="store_true", help="judge 时用 open3d 3D 视图")
    ap.add_argument("--recheck", action="store_true",
                    help="复核模式:独立计划/记录文件(10帧/天气,种子43)")
    a = ap.parse_args()
    if a.recheck:
        PLAN = os.path.join(OUT, "spotcheck_recheck_plan.json")
        JUDG = os.path.join(OUT, "spotcheck_recheck_judgments.csv")
    if a.cmd == "make_plan":
        if a.recheck:
            make_plan(n_per_weather=10, seed=43, tag="recheck")
        else:
            make_plan()
    elif a.cmd == "judge":
        judge(a.fid, a.o3d)
    else:
        stats()
