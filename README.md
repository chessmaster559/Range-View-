# Range-View: 恶劣天气点云距离视图分割与 SALSA-guided 实验代码库

本仓库面向 **SemanticSTF** 四种恶劣天气（`dense_fog`、`light_fog`、`rain`、`snow`）激光雷达点云 `64×2048` 距离视图语义分割研究，提供：

1. **几何/特征对照主干**（`B1`、`B2`、`B2c`、`C0`–`C3`、`SALSA-full`）
2. **SALSA 深度跃变冲突诊断与上采样介入流水线**（Task A–C：`diagnose` / `intervene`）
3. **同初值配对训练与统一统计重评流水线**（Task D：`SALSA-full` vs `SALSA-guided` 的 `fit` / `confirm` / `bench`）

> **设计原则**：**代码仓库与实验数据目录完全分离**。任意新机器只需 `git clone` 本仓库，再通过 `--root "$EXP_ROOT"` 或环境变量 `EXP_ROOT` 指向存放 `02_processed/` 与 `04_runs/` 的目录即可运行。

---

## 1. 代码结构与模块说明

### 1.1 核心主线模块（当前实验入口）

| 文件 | 核心职责 | 主要接口 / 类 |
| --- | --- | --- |
| `rv_experiment.py` | 统一 CLI 总入口 | `check` / `manifest` / `smoke` / `diagnose` / `intervene` / `fit` / `confirm` / `bench` / `pack-reports` |
| `rv_workflow_tools.py` | 跨机数据校验与报告打包 | `generate_data_manifest`、`verify_data_manifest`、`pack_reports` |
| `03_code/salsa_model.py` | 纯模型结构与物理几何算子 | `compute_coarse_grid`、`bilinear_neighbors`、`compute_conflict_info`、`SalsaNextLite` |
| `rv_salsa_diag.py` | Task A/B 诊断与 Task C 冻结介入 | `run_diagnose`（冲突分箱、`Oracle` 上界、组图）、`run_intervene`（`orig`/`guided`/`permuted` 负对照与不变性核验） |
| `rv_train.py` | 配对训练调度 | `train`（`C0`–`C3`）、`train_salsa_pair` / `train_salsa_arm`（`SALSA-full` vs `SALSA-guided`） |
| `rv_eval.py` | 严格权重加载与统计评估 | `load_model_with_meta`、`evaluate`、`compare_from_npz`、`compare`（支持 95% / 97.5% 配对 Bootstrap） |
| `rv_core.py` | 数据集读取与公共工具 | `FrameDataset`、`legacy_module`、`salsa_module`、`build_salsa`、`build_model`、`features`、`frame_confusions`、`mean_iou` |
| `rv_features.py` | 距离视图输入特征构造 | 多尺度通道构造（供 `C0`–`C3` 使用） |
| `rv_projection.py` | 原始点云投影 | `project`（用于 `--raw-dir` 端到端主机延迟基准测试） |
| `tests_salsa_guided.py` | CPU 单元测试与合成数据端到端验证 | `unittest` 6 项完整校验（双线性等价、中位数、`a=0`、`permute` 负对照与反向梯度等） |

### 1.2 辅助脚本与跨机协同目录

- `.github/workflows/ci.yml`：每次推送到 `main` 或发起 PR 时自动执行 CPU `smoke` 与 `tests_salsa_guided.py`，防止未验证代码合入主干。
- `manifests/`：跨机数据/权重校验清单目录（`data_checksums.sha256`）。
- `reports/`：通过 `pack-reports` 抽取出的轻量结果摘要目录（`.csv` / `.json` / `.png` / `ENVIRONMENT.json`，不含权重）。
- `scripts/run_beyond_salsa.ps1` / `scripts/run_beyond_salsa.sh`：跨平台一键脚本（分阶段执行 `preflight` / `diagnose` / `train` / `all`）。
- `scripts/stage_exp_root.ps1` / `scripts/stage_exp_root.sh`：云盘/网络盘 <-> 本地 SSD 数据暂存与结果回传脚本。
- `scripts/freeze_env.ps1` / `scripts/freeze_env.sh`：在主力训练机锁定当前 Python/PyTorch/CUDA 包版本到 `requirements-lock.txt`。
- `notebooks/RangeView_BeyondSALSA_Colab.ipynb`：Google Colab GPU 一键执行 Notebook。
- `03_code/d7_formal_confirm.py` 与 `03_code/run_next_steps.{ps1,sh}`：**路线 A — 方向七（雪天语义可判定性 + 方位空洞/回波一致性占据联合学习）** 正式预算确认脚本（支持 3 种子 `42/123/2024`、`CosineAnnealingLR` + `GradScaler`、`best.pth` 保存与 10,000 次配对帧级 Bootstrap）。
- `run_4070.ps1`：旧版 `B1`/`B2`/`C0`–`C3` 基准流水线脚本。
- `03_code/s00_* ~ s26_*`：历史基线脚本（`s23_train_method_baseline.py` 已复用 `03_code/salsa_model.py`，`s07_train_joint.py` 供 `B1`/`B2`/`B2c` 权重还原使用）。
- `轻量RangeView实验与实现方案.md`：初代架构与对照实验说明。

---

## 2. 新机器 `git clone` 快速部署指南

### 2.1 克隆代码与安装环境

```bash
git clone --branch main https://github.com/chessmaster559/Range-View-.git
cd Range-View-
```

先安装对应平台与 CUDA 版本的 PyTorch（`torch>=2.1`，示例以 CUDA 12.1 为例），再安装其余依赖：

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 2.2 准备 / 定位实验根目录 `EXP_ROOT`（数据集所在主机常见两种放法）

假设你的另一台主机上已经存放了 `02_processed/` 与历史基线 `04_runs/`：

- **放法 A（推荐，免配置路径）**：直接进入数据所在根目录克隆本仓库：
  ```bash
  cd /path/to/your_dataset_host_root   # 内含 02_processed/ 和 04_runs/
  git clone --branch main https://github.com/chessmaster559/Range-View-.git
  cd Range-View-
  ```
  当未传 `--root` 且未设置 `EXP_ROOT` 时，`rv_experiment.py` 会自动检查当前目录 `.` 与上一级目录 `..` 是否包含 `02_processed/` 并自动绑定。
- **放法 B（任意目录独立克隆）**：克隆在任意位置，再显式指定 `EXP_ROOT`（或命令中传 `--root "$EXP_ROOT"`）：
  - Linux / macOS：`export EXP_ROOT="/path/to/EXP_ROOT"`
  - Windows PowerShell：`$env:EXP_ROOT = "D:\path\to\EXP_ROOT"`

`EXP_ROOT` 内部目录结构约定如下（与旧脚本完全兼容，支持 JSON 或 YAML 格式的 `config.yaml`）：

```text
EXP_ROOT/
├── 02_processed/
│   ├── splits/
│   │   ├── dense_fog_split.json
│   │   ├── light_fog_split.json
│   │   ├── rain_split.json
│   │   └── snow_split.json
│   └── rangeview/
│       ├── dense_fog/*.npz
│       ├── light_fog/*.npz
│       ├── rain/*.npz
│       └── snow/*.npz
└── 04_runs/
    ├── SALSA_s42/best.pth        # 可选，用于 Task A-C 冻结权重诊断/介入
    ├── SALSA_s123/best.pth
    ├── SALSA_s2024/best.pth
    ├── B1_s42/{best.pth,config.yaml}
    └── ...
```

设置环境变量（Linux/macOS）：

```bash
export EXP_ROOT="/path/to/EXP_ROOT"
```

或 Windows PowerShell：

```powershell
$env:EXP_ROOT = "D:\path\to\EXP_ROOT"
```

### 2.3 运行环境与代码自检（无数据也可先跑）

```bash
python rv_experiment.py smoke --root . --device cpu
python tests_salsa_guided.py
```

接上 GPU 且配置好 `$EXP_ROOT` 后运行数据与历史权重预检：

```bash
python rv_experiment.py smoke --root . --device cuda
python rv_experiment.py check --root "$EXP_ROOT" --weather dense_fog
```

---

## 3. SALSA-guided 算法改动要点

- **目标问题**：`SalsaNextLite` 原版在解码阶段使用无条件空间双线性插值 `F.interpolate(d2, size=f1.shape[2:], mode="bilinear")`，在前景小目标（`person`、`pole`、`car`、`traffic-sign` 等）与远景背景紧邻的深度跃变带上会将背景粗尺度特征混入前景像素。
- **核心改动（`SALSA-guided`，仅新增 1 个可学习参数 `alpha_logit`）**：
  1. 对有效深度掩码上的 `2×2` 粗网格计算精确有效点深度中位数（`compute_coarse_grid`，2/4 个有效点取中间两个平均）。
  2. 基于 `align_corners=False` 双线性 4 个去重邻居权重计算逐像素粗邻居相对深度极差：
     $$J(p) = \frac{r_{\max}(p) - r_{\min}(p)}{\max(r_{\max}(p), 1.0)}$$
     有效支撑邻域 $\ge 2$ 且 $J(p) \ge 0.20$ 的位置定义为深度冲突区 $R$（`d1` `3×3` 卷积影响域为 $R^+$）。
  3. 仅在 $R$ 内计算深度亲和度加权重构 $g(p)$，并与双线性特征 $u(p)$ 残差融合：
     $$\text{up\_d2}(p) = u(p) + \sigma(\alpha_{\text{logit}}) \cdot (g(p) - u(p)), \quad \tau = 0.20$$
  4. **输出与权重隔离**：新训练权重保存在 `04_runs/salsa_guided/`，诊断与新实验结果保存在 `05_results/salsa_guided/`，不覆盖任何历史 `04_runs/SALSA_s*` 或 `05_results/rv_geometry/` 产物。

---

## 4. 完整实验执行流程（Task A–D）

> **注意**：在 `Task A–C` 未验证通过前，**只读取 `val` 划分**，不要提前用 `test` 调参。

### Step 1 — Task A & B：冻结权重误差诊断（仅 `val`）

```bash
python rv_experiment.py diagnose \
  --root "$EXP_ROOT" \
  --model SALSA-full \
  --weather dense_fog \
  --split val \
  --seeds 42 123 2024 \
  --source legacy \
  --device cuda
```

- **主要输出**：`$EXP_ROOT/05_results/salsa_guided/diagnose/dense_fog_val/` 下的 `manifest.json`、`baseline_val.csv`、`conflict_bins_s{seed}.csv`、`class_confusions_s{seed}.csv`、`oracle_regions.csv` 及典型冲突可视化图。
- **判断门槛**：若 `oracle_regions.csv` 中修复 $R^+$（3×3 膨胀冲突区）带来的整体理想增益 `< 0.010`（1.0 个百分点），则应重新评估上采样细化路线；若 `>= 0.010`，继续 Step 2。

### Step 2 — Task C：冻结双线性特征介入与负对照（仅 `val`）

```bash
python rv_experiment.py intervene \
  --root "$EXP_ROOT" \
  --model SALSA-full \
  --weather dense_fog \
  --split val \
  --seeds 42 123 2024 \
  --tau 0.20 \
  --blend-a 0.50 \
  --source legacy \
  --device cuda
```

- **主要输出**：`$EXP_ROOT/05_results/salsa_guided/intervene/intervene_dense_fog_val.csv` 与 `.json`。
- **关键核查列**：
  - `max_a0_diff < 1e-6` 且 `outside_Rp_changed_guided == 0`（实现严格零副作用等价性）；
  - `delta_guided_vs_orig > 0` 且 `delta_guided_vs_permuted > 0`（证明物理深度排序确实有效，而非随机平滑）。

### Step 3 — Task D-1：同初值配对训练 `SALSA-full` vs `SALSA-guided`

```bash
python rv_experiment.py fit \
  --root "$EXP_ROOT" \
  --models SALSA-full SALSA-guided \
  --weather dense_fog \
  --seeds 42 123 2024 \
  --epochs 50 \
  --batch 8 \
  --lr 1e-4 \
  --tau 0.20 \
  --device cuda
```

- 代码会自动检测物理显存（`batch=8` OOM 时自动降为 `physical_batch=4 + grad_accum=2` 保持等效总 batch=8），并从同一 `SALSA-full` 初始权重副本与完全一致的 Batch/Shuffle 顺序启动两臂训练，ckpt 写入 `$EXP_ROOT/04_runs/salsa_guided/`。

### Step 4 — Task D-2：四天气 `test` 统一重评与 Bootstrap 检定

```bash
python rv_experiment.py confirm \
  --root "$EXP_ROOT" \
  --models SALSA-full SALSA-guided \
  --baseline SALSA-full \
  --weather dense_fog \
  --weathers dense_fog light_fog rain snow \
  --split test \
  --seeds 42 123 2024 \
  --repeats 10000 \
  --source guided \
  --device cuda
```

- **主要输出**：`$EXP_ROOT/05_results/salsa_guided/comparison_dense_fog_{weather}.json`（含 `ci_95`、`ci_97_5`、零并集敏感性分析与每轮指标）。

### Step 5 — 部署端到端推理延迟实测（建议在目标 RTX 4070 本机运行）

```bash
python rv_experiment.py bench \
  --root "$EXP_ROOT" \
  --models SALSA-full SALSA-guided \
  --seed 42 \
  --repeats 200 \
  --source guided \
  --device cuda
```

如持有原始 `.bin`  validation 点云，可追加 `--raw-dir /path/to/raw_bins` 同步测量完整主机端到端延迟。

### 一键分段脚本

- Linux / 云端 GPU：
  ```bash
  bash scripts/run_beyond_salsa.sh "$EXP_ROOT" preflight   # smoke + tests + check
  bash scripts/run_beyond_salsa.sh "$EXP_ROOT" diagnose    # Task A-C (val)
  bash scripts/run_beyond_salsa.sh "$EXP_ROOT" train       # Task D (fit + confirm + bench)
  ```
- Windows PowerShell：
  ```powershell
  .\scripts\run_beyond_salsa.ps1 -ExperimentRoot "$EXP_ROOT" -Stage preflight
  .\scripts\run_beyond_salsa.ps1 -ExperimentRoot "$EXP_ROOT" -Stage diagnose
  .\scripts\run_beyond_salsa.ps1 -ExperimentRoot "$EXP_ROOT" -Stage train
  ```

---

## 5. 跨机器运行与结果回传流程（标准协同优化）

1. **GitHub Actions CI 门禁**（`.github/workflows/ci.yml`）  
   每次推向 `main` 都会在 GitHub 云端自动跑 `python rv_experiment.py smoke --root . --device cpu` 与 `python tests_salsa_guided.py`，只有测试全绿才代表主干可用。

2. **数据与基线权重 SHA256 一致性校验**  
   - 在拥有权威数据集与历史基线权重的机器运行一次：
     ```bash
     python rv_experiment.py manifest --root "$EXP_ROOT" --manifest-mode generate
     git add manifests/data_checksums.sha256 && git commit -m "Record EXP_ROOT checksums" && git push
     ```
     （如需连同全部 `.npz` 帧一起校验，可追加 `--include-frames`。）
   - 其他机器 `git clone` 并准备完 `$EXP_ROOT` 后，执行 `python rv_experiment.py check --root "$EXP_ROOT"` 会自动校验该清单是否完整且无损坏/错版文件。

3. **网盘/挂载盘暂存到本地 SSD 加速**  
   在 Colab Drive FUSE 或远程共享盘环境下直接读数万小文件 `.npz` 较慢，先暂存到本地 NVMe 再运行、跑完只同步新产物：
   ```bash
   bash scripts/stage_exp_root.sh "/path/to/drive_exp_root" "/tmp/local_exp_root" sync_in
   export EXP_ROOT="/tmp/local_exp_root"
   # ... 运行 diagnose / intervene / fit / confirm / bench ...
   bash scripts/stage_exp_root.sh "/path/to/drive_exp_root" "/tmp/local_exp_root" sync_out
   ```
   Windows 对应使用 `scripts/stage_exp_root.ps1 -CloudRoot ... -LocalRoot ... -Mode sync_in|sync_out`。

4. **轻量结果一键打包进 `reports/` 回传 Git**  
   实验完成后，无需拷走几十 MB/GB 权重，一条命令抽取全部 `.csv` / `.json` / `.png` 及环境指纹（自动过滤 `.pt`/`.pth`/`.npz`）：
   ```bash
   python rv_experiment.py pack-reports --root "$EXP_ROOT" --tag 4070_exp1
   git add reports/ && git commit -m "Add 4070_exp1 results" && git push
   ```
   然后你在另一台机 `git pull` 即可直接查看全部图表、置信区间和日志。

5. **运行环境版本锁定与溯源**  
   - 在主力运行机锁定当前依赖栈：
     ```bash
     bash scripts/freeze_env.sh          # Linux/Colab -> requirements-lock.txt
     .\scripts\freeze_env.ps1            # Windows      -> requirements-lock.txt
     ```
   - `diagnose`（`manifest.json`）、`confirm`（`comparison_*.json`）、`bench`（`latency_*.json`）及 `pack-reports`（`ENVIRONMENT.json`）均会自动记录 `git_commit`、`python_version`、`torch_version`、`cuda_version` 和 GPU 型号。

---

## 6. 超越验收门禁（参考）

1. **准确率门禁**：相对同条件 `SALSA-full` 至少提升 `+1.0` 个百分点（`+0.010` mIoU），跨帧/场景配对 Bootstrap 95% 置信区间下界 `> 0`，跨四天气均值不退步（`>= 0`）。
2. **资源门禁**：总参数量 `<= 5M`；**最终部署延迟 `batch=1, p95 <= 30 ms` 必须在目标 RTX 4070 机器上用 `bench` 实测确认**。

---

## 7. 路线 A：方向七正式预算确认（`snow` 语义可判定性 + 方位空洞/回波一致性）

> 注：方向十一（`SALSA-guided`）在验证集 `Task C` 触发 `No-Go` 后已规范封存；主线按路线 A 推进方向七（`03_code/d7_formal_confirm.py`）。

- **一键运行三颗种子（`42 / 123 / 2024`）并出 10,000 次配对 Bootstrap 汇总**：
  - Linux / macOS：
    ```bash
    bash 03_code/run_next_steps.sh "$EXP_ROOT"
    ```
  - Windows PowerShell：
    ```powershell
    .\03_code\run_next_steps.ps1 -ExperimentRoot "$EXP_ROOT"
    ```
- **或分种子独立执行**：
  ```bash
  python 03_code/d7_formal_confirm.py --root "$EXP_ROOT" --seed 42
  python 03_code/d7_formal_confirm.py --root "$EXP_ROOT" --seed 123
  python 03_code/d7_formal_confirm.py --root "$EXP_ROOT" --seed 2024
  python 03_code/d7_formal_confirm.py --root "$EXP_ROOT" --summarize
  ```
- **输出产物**：
  - 模型权重：`04_runs/d7_formal/{baseline,occ_only,mtl,ray_joint}_s{seed}/best.pth`
  - 结果汇总：`05_results/d7_formal_confirm.json`（含三颗种子 `MEAN±SD (ddof=1)`、`recall@5%FPR`、逐帧 `frame_aps` 与 10,000 次配对 Bootstrap 95% CI）。
  - 自检单测：`python tests_d7_confirm.py`
