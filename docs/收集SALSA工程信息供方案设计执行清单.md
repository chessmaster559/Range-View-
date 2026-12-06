# 收集超越 SALSA 方案设计所需工程信息的执行清单（给数据集主机 Agent 执行）

> **任务性质**：**纯只读审计 + 验证集计时探针（零重新训练、不修改任何现有模型权重、不重写历史主表）**。  
> **执行目标**：从数据集主机收集 `SALSA-full (0.475M)` 相比基线与真实误差结构的完整实测证据、数据/投影约束及目标 RTX 4070 硬件基线，整理成一份可直接交给 GPT 进行“超越 SALSA 语义分割算法设计”的定量输入包。
>
> **严格红线**：
> 1. 严禁修改 `01_data/`、`02_processed/`、`04_runs/SALSA_s*`、`04_runs/B1_s*` 与 `05_results/final/`、`05_results/salsa_guided/diagnose_v2/` 已有产物；
> 2. 严禁为了凑信息而在测试集（`test`）上做任何新推理或调参；涉及 `test` 的逐类/全量指标**仅允许读取主机盘上已保存的历史汇总/逐帧资产文件**；
> 3. 所有需要现场新运行的计时/探针只允许读 `val` 划分或合成张量，且输出隔离到临时目录或 `05_results/salsa_audit/`；
> 4. 一切输出数字必须注明**来源文件绝对/相对路径、划分（`train`/`val`/`test`）、种子、以及是否为实测**，缺失则如实写 `MISSING`，禁止推算填充。

---

## 一、需要收集的 6 项核心信息与执行指令

请依次完成以下 6 项检查，并按文末「二、标准回传格式」整理输出一份完整结果报告（Markdown 或存入 `$EXP_ROOT/05_results/salsa_audit/salsa_engineering_brief.md`）。

### 任务 1：提取已跑完的 `SALSA-full` 诊断明细（方向十一 Task A/B 现有文件）

在 `$EXP_ROOT/05_results/salsa_guided/diagnose_v2/diagnose/dense_fog_val/`（或主机实际保存该轮 `diagnose` 的目录）读取并汇总以下已有文件（**不重新跑 `diagnose`**）：

1. `manifest.json` 与 `baseline_val.csv`：
   - 记录 3 颗种子（`42, 123, 2024`）各自的 `global_miou`、`overall_err_rate`、`coarse_empty_pct`、`fg_mismatch_ge20pct`、`weight_sha256`、`split_sha256`。
2. `conflict_bins_s42.csv`、`conflict_bins_s123.csv`、`conflict_bins_s2024.csv`：
   - 汇总每个分箱（`no_support`, `J=[0,0.1)`, `[0.1,0.2)`, `[0.2,0.4)`, `[0.4,1.0]`, `semantic_boundary`）在 3 颗种子均值下的：`valid_pts_share`、`err_share_of_all`、`cond_err_rate`，以及重点前景类（`car`, `person`, `trunk`, `pole`, `traffic-sign`）的点数与误分率。
3. `class_confusions_s42.csv`、`class_confusions_s123.csv`、`class_confusions_s2024.csv`：
   - 提取全部 **19 个有效类别** 在 `dense_fog val` 上的：类别名、有效点数（support）、3 种子平均 IoU / 召回率 / 精确率、距离分段（如近/中/远）准确率，以及每类的主要 Top-3 误分类别与混淆比例。
4. `oracle_regions.csv`：
   - 完整列出 `R`、`R+` 及聚焦类的理想提升幅度和绝对值。

---

### 任务 2：读取 `SALSA` 与 `B1 / B2c / HEAVY` 的历史训练曲线及测试集逐类对照（仅读磁盘已有文件）

1. **训练动力学**：读取 `$EXP_ROOT/04_runs/SALSA_s{42,123,2024}/config.yaml` 与 `log.csv`（如另有 `B1_s*/log.csv` 一并对照）：
   - 提取每颗种子跑了多少 epoch（是否早停、最佳 epoch 是第几轮）、首轮/末轮/最佳轮的 `train_loss` 与 `val_miou`、总训练耗时（`minutes`）及参数量 `params_M`。
2. **历史 `test` 集逐类 IoU 对照（只读，不新跑 `test`）**：
   - 检索 `$EXP_ROOT/05_results/`、`$EXP_ROOT/05_results(2)/` 及 `$EXP_ROOT/06_archive/` 中是否存有 `SALSA` 与 `B1` / `B2c` / `HEAVY` 的 `perclass` / `frame_metrics` / `final_results` 文件（例如 `perclass_summary.csv`、`eval_summary.csv`、`final_results.csv`、`final_statistics.csv` 等）；
   - 如果已有 `SALSA` 在四天气 `test` 上的逐类 IoU 或与 `B1` 逐类对比，请完整提取；如果历史产物里只保存了总 mIoU 而无 `SALSA` 逐类 `test` IoU，请明确标注 `NO_SAVED_TEST_PERCLASS_FOR_SALSA`（**严禁重跑 `test`**）。
3. **验证当前主库与历史结果中的 `SALSA` 落差背景**：
   - 列出 `splits/dense_fog_split.json` 中 `train / val / test` 各自包含的采集序列 ID（按帧名前缀分组）与每组帧数；
   - 在 **只读取 `train` 与 `val` 与已归档 `data_audit.json`** 的前提下，统计 `train` 与 `val` 各类别有效点数长尾分布（不重跑或窥视 `test`）。

---

### 任务 3：数据文件结构、原始 3D 点云可用性与投影信息损失审计（只读脚本）

请运行一段只读 Python 检查脚本，明确回答以下 4 个硬约束问题：

1. **`.npz` 实际字段与格式**：
   - 随机抽取 `$EXP_ROOT/02_processed/rangeview/dense_fog/*.npz` 3 帧，打印全部 keys、每个 array 的 `shape`、`dtype`、有效值范围（确认是否包含 `point_idx`、原始 `x,y,z` 或只存 `range, intensity, label, mask`）。
2. **原始 3D `.bin` 与 `.label` 原始数据可用性**：
   - 检查 `$EXP_ROOT/01_data/` 下是否存在 `SemanticSTF` 四天气原始点云（`.bin`）与原始点级标签（`.label`），统计每种天气 train/val 对应的原始帧文件是否齐全，确认新算法**是否能读原始 3D 坐标 `(x, y, z, intensity, ring)`** 还是**输入被约束在 `02_processed/rangeview/*.npz`**。
3. **64×2048 投影遮挡与丢点损失量化**（若 `01_data/SemanticSTF` 原始 `.bin` + `.label` 可读，仅在 `dense_fog val` 78 帧上统计，不碰 `test`）：
   - 统计每帧原始有效 3D 点数 vs 投影到 `64×2048` 后保留的最近回波像素数；
   - 统计被视场外丢弃比例、以及**因多点落入同一 `(row, col)` 像素仅保留最近点（`amin` 覆盖）而被遮挡丢弃的 3D 点比例**；
   - 特别统计在前景小目标（`person`, `bicycle`, `motorcycle`, `pole`, `traffic-sign`, `trunk`）上，被投影冲突覆盖掉的点数占比；
   - 对比两种指标定义差距：假如用 `64×2048` GT 像素标签评估 vs 把 `64×2048` 像素最近点标签广播回原始 3D 点云后评估（确定投影重映射上限损失）。
4. **`s02` / `config` 与项目数据集规范核对**：
   - 检查 `$EXP_ROOT/03_code/configs/`（如有 `datasets.yaml`、`splits.yaml`、`train.yaml`、`evaluation.yaml`）中关于传感器 FOV/分辨率/预训练/重评规则的全部生效参数。

---

### 任务 4：目标机器硬件、时延基线与显存余量实测（RTX 4070 / 目标部署机）

请进入仓库目录 `Range-View-`，使用隔离输出目录 `$EXP_ROOT/05_results/salsa_audit` 运行以下只读测速命令（均只在 `val` 划分和合成张量运行，不改模型参数）：

1. **RTX 4070（或当前主力卡）下 `SALSA-full` vs `B1` 推理耗时基线**（若同时持有 `01_data` 原始 `.bin` 验证帧目录，可额外加传 `--raw-dir`）：
   ```bash
   python rv_experiment.py bench \
     --root "$EXP_ROOT" \
     --models SALSA-full B1 \
     --weather dense_fog \
     --seed 42 \
     --repeats 200 \
     --source legacy \
     --device cuda \
     --out-dir "$EXP_ROOT/05_results/salsa_audit"
   ```
   记录输出 JSON 中的 `device`、`torch_version`、`parameters`、`forward_ms_p50_p95`、`decoded_rv_to_cpu_labels_ms_p50_p95`、`raw_host_points_to_host_labels_ms_p50_p95`（如有）与 `gpu_peak_MiB`。
2. **`SALSA-full` 训练显存与单轮耗时探针**（用合成 `torch.randn` 张量跑 1 次前向+反向测显存上限，不碰数据集和运行目录）：
   - 分别在 `batch=4`、`batch=8`、`batch=16`（AMP `float16`）下测量 `(B, 2, 64, 2048)` 前向+反向峰值显存（MiB），核对目标 8GB/12GB 显存下还能容纳多大的网络/通道/特征分辨率升级。
3. **本机环境指纹**：
   - 执行 `nvidia-smi` 记录 GPU 型号、显存总量、空闲进程数/利用率，以及当前主机 CPU 型号、内存总量、Python/PyTorch/CUDA 版本。

---

### 任务 5：历史其他对照与可复用资产清单（核对训练预算与数据边界）

1. 检查 `$EXP_ROOT/04_runs/` 下当前实际留存的所有完整权重目录清单（特别是 `pretrained_kitti_s*`、`SALSA_s*`、`B1_s*`、`B2_s*`、`HEAVY_s*`、`B1XYZ_s*`、`O1_s*`、`A8_s*` 等），确认哪些可用、对应 `config.yaml` 参数。
2. 核对 `$EXP_ROOT/02_processed/` 下当前**除 SemanticSTF 四天气外**，是否还留存可直接读取的 `SemanticKITTI`（00–10）或 `WADS` 投影 `.npz` 文件、帧数及可用状态（用于判断 GPT 提出的候选算法**能否使用晴天预训练 / 四天气联合训练 / 域适应增广**）。
3. 核对并明确记录本次“超越 SALSA”任务的**协议规则边界**：
   - 允许的训练数据范围：`仅 dense_fog 403 帧从零训` vs `允许四天气联合` vs `允许 SemanticKITTI 预训练`；
   - 主评价口径：`只打赢 dense_fog test (0.21087 + >= 0.010)` 还是 `四天气全部提升`；`2D range-view mIoU` 还是 `全 3D 点云 mIoU`；
   - 资源硬边界：参数上限（如 `<= 5M`）、目标部署端到端延迟上限（RTX 4070 `batch=1`, `p95 <= 30 ms`）。

---

### 任务 6：把已验证失败的 12 条路线冻结为“GPT 禁区约束清单”

在回传包中明确列出迄今已经系统证伪或止损的方案，避免 GPT 重复设计无效机制：
- 已排除的伪标签噪声学习（抽检准确率 `35.6%`）、不确定性软加权 `O1/A8`、显式 `B1-XYZ` 与 5 通道几何注入 + FFT 频域解耦（`C2/PFD`）、纯容量堆砌（`HEAVY 1.155M`: `0.15218` 仍比 `SALSA 0.475M: 0.21087` 低近 6 点）、冻结后验候选收益门控（`D-value`）、冻结 `d2→f1` 冲突引导插值（`SALSA-guided Task C No-Go`），以及雪天 `invalid` 联合多任务/图传播/占空正则等。

---

## 二、标准回传格式要求

请执行完以上只读收集后，按下列章节顺序整理为完整 Markdown 文档返回（如某项无法取得，保留标题并写 `MISSING: <原因>`）：

```markdown
# Range-View 超越 SALSA 工程现场实测信息包

## 1. 环境与硬件实测基线
- GPU / 显存 / CUDA / PyTorch / Python / 当前 GPU 空闲状态
- SALSA-full vs B1 `bench` 实测（forward / decoded-to-cpu / raw-to-host p50/p95 与 peak VRAM）
- SALSA-full 训练 batch=4/8/16 峰值显存探针结果

## 2. 数据形态、3D 投影损失与可用资产审计
- .npz 真实 keys 与 dtype
- 01_data 原始 SemanticSTF .bin/.label 与 SemanticKITTI/WADS 可用性
- dense_fog val 投影丢点 & 遮挡覆盖率统计（含重点前景小目标覆盖损失 & 2D vs 3D 口径差异）
- 04_runs 现存可用预训练/基线权重清单

## 3. SALSA-full 误差结构明细（dense_fog val + 已有 test 资产）
- 3 种子 baseline_val 与 conflict_bins 汇总表
- 19 类逐类 IoU、support、按距离分桶准确率及 Top 混淆矩阵对
- SALSA log.csv 训练收敛曲线摘要（best epoch, train loss, val mIoU）
- train / val 各类别有效点数长尾分布统计（及已有历史 test 逐类数据如存在）

## 4. 已验证硬规则边界与 GPT 禁区清单
- 训练数据允许范围（单天气 / 四天气 / KITTI 预训练）
- 胜负指标口径（2D vs 3D，dense_fog vs 四天气）与部署门禁（参数/p95 时延/显存）
- 12 个已证伪机制禁区列表
```
