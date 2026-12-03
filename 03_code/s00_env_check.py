# -*- coding: utf-8 -*-
"""s00 环境自检：打印环境信息并实测一次 GPU 运算。对应操作流程 3.0 节。"""
import sys
import importlib

print("=" * 60)
print("环境自检报告")
print("=" * 60)
print(f"[Python]    {sys.version.split()[0]}")

try:
    import torch
    print(f"[PyTorch]   {torch.__version__}")
    print(f"[CUDA可用]  {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[显卡型号]  {torch.cuda.get_device_name(0)}")
        print(f"[CUDA版本]  {torch.version.cuda}")
        print(f"[显存总量]  {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        x = torch.rand(4096, 8, device="cuda")
        y = x @ x.T
        torch.cuda.synchronize()
        print(f"[GPU实测]   通过（结果 {y[0, 0].item():.2f}）")
        print(f"[实测显存]  {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB")
except Exception as e:
    print(f"[PyTorch]   异常: {e}")

for lib in ["open3d", "numpy", "pandas", "sklearn", "tqdm", "matplotlib", "scipy", "yaml"]:
    try:
        m = importlib.import_module(lib)
        print(f"[{lib}]  {getattr(m, '__version__', '已安装')}")
    except ImportError:
        print(f"[{lib}]  未安装")
print("=" * 60)
print("全部 [CUDA可用]=True 且 [GPU实测] 通过 → 在记录表「2 开工参数」页标注环境确认通过")
