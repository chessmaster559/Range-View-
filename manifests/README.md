# Data & Checkpoint Checksum Manifests

此目录用于存放跨机器同步 `EXP_ROOT` 时的校验清单（例如 `data_checksums.sha256`）。

在存有权威数据集与历史基线权重的主机生成：

```bash
python rv_experiment.py manifest --root "$EXP_ROOT" --manifest-mode generate
```

在新机器 `git clone` 并同步好 `$EXP_ROOT` 后校验（`check` 与 `preflight` 在检测到清单存在时也会自动校验）：

```bash
python rv_experiment.py manifest --root "$EXP_ROOT" --manifest-mode verify
```
