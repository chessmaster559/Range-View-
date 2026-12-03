# -*- coding: utf-8 -*-
"""统一配置入口 + 代码版本哈希（玻尔 P2-7 / P2-9）。

所有脚本从这里读配置，不再各自写死 FOV / ddof / bootstrap 次数 / 路径。
每次运行可调用 save_run_signature(run_dir) 把"实际生效配置 + 相关代码 SHA-256"
写入 run_dir/run_signature.json，保证训练与评估口径可追溯、不分叉。

【唯一主流程（发布用，从原始数据到结果表）】
  1. s01_check_dataset.py        数据/标签体检（raw&0xFFFF）
  2. s02_project_lidar.py        按传感器配置投影（ring优先/视场外剔除/强度归一）
  3. s03_make_splits.py          阻断式划分（official优先/sequence间隔带 + 断言）
  4. s05_gen_pseudo_labels.py    伪标签（抽检0.356<0.80 → No-Go降级，见台账）
  5. s07/s13/s14/s17/s23/s24     训练：B系列 / KITTI预训练 / 联合 / CAP10x / SALSA对照 / B1-XYZ消融
  6. s08/s15                     评估（逐帧mIoU落盘 + 全矩阵）
  7. s09/s10/s16/s18/s20/s22     分析与图表（相关性/主图/帧级校准/选择性预测/英文图）
  8. compute_ci.py               配对CI（帧级，主比较A8 vs B2 + --holm批量）
  9. s25_tests.py                单元测试（19项，秒级）

【路径参数化】所有脚本 ROOT 支持环境变量 EXP_ROOT 覆盖（兼容旧名 PROJECT_ROOT），发布时：
  set EXP_ROOT=/path/to/Scratch_Experiment   (Windows)
  未设置时回退到脚本所在项目的上一级目录（无本机硬编码路径，便于第三方复核）。

【旧脚本隔离】仅用于打白块改图的旧 PIL 版 s22 不存在（当前 s22 为干净重绘版）；
  s02b/s05b 为校验/抽检工具，保留但不在主流程关键路径上。
"""
import os
import json
import hashlib
import datetime

ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT",
                     os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CFG_DIR = os.path.join(ROOT, "configs")

try:
    import yaml
    _HAS_YAML = True
except ImportError:
    _HAS_YAML = False


def _load(name):
    p = os.path.join(CFG_DIR, name + ".yaml")
    if _HAS_YAML:
        return yaml.safe_load(open(p, encoding="utf-8"))
    # 极简 fallback：无 PyYAML 时至少不崩（本项目已确认 PyYAML 6.0.3 可用）
    raise RuntimeError("需要 PyYAML：pip install pyyaml")


def datasets():
    return _load("datasets")


def splits():
    return _load("splits")


def train():
    return _load("train")


def evaluation():
    return _load("evaluation")


def sensor(name):
    """取某数据集投影配置；找不到抛错而非静默用默认值（防止口径悄悄回退）。"""
    cfg = datasets()["sensors"]
    if name not in cfg:
        raise KeyError(f"configs/datasets.yaml 未定义传感器 {name}；可选 {list(cfg)}")
    return cfg[name]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_hashes():
    """返回 03_code 下所有 *.py 的 SHA-256（代码版本指纹）。"""
    code_dir = os.path.join(ROOT, "03_code")
    return {f: sha256_file(os.path.join(code_dir, f))
            for f in sorted(os.listdir(code_dir)) if f.endswith(".py")}


def save_run_signature(run_dir, extra=None):
    """把生效配置+代码哈希写入 run_dir/run_signature.json。"""
    os.makedirs(run_dir, exist_ok=True)
    sig = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "configs": {n: _load(n) for n in ("datasets", "splits", "train", "evaluation")},
        "config_sha256": {n: sha256_file(os.path.join(CFG_DIR, n + ".yaml"))
                          for n in ("datasets", "splits", "train", "evaluation")},
        "code_sha256": code_hashes(),
    }
    if extra:
        sig["extra"] = extra
    out = os.path.join(run_dir, "run_signature.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(sig, f, indent=2, ensure_ascii=False)
    return out


if __name__ == "__main__":
    print("配置加载器自检 OK")
    print("传感器:", list(datasets()["sensors"]))
    print("bootstrap次数:", evaluation()["statistics"]["n_bootstrap"],
          " ddof:", evaluation()["statistics"]["std_ddof"])
    print("划分模式:", splits()["splits"]["mode"], " KITTI验证序列:", splits()["splits"]["kitti_val_sequence"])
