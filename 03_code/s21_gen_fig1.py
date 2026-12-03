# -*- coding: utf-8 -*-
"""s21 生成 fig1 网络结构图（本文 LiteUNet + 不确定性副头，0.118M）。

纯绘图脚本，不涉及训练、不读取测试集。输出 05_results/figures/fig1_architecture.png。
600 dpi，中文标签，框内文字已精简、说明框移至左上角、副头箭头绕过编码器。
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.environ.get("EXP_ROOT", os.environ.get("PROJECT_ROOT",
                      os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = os.path.join(ROOT, "05_results", "figures", "fig1_architecture.png")
os.makedirs(os.path.dirname(OUT), exist_ok=True)

fig, ax = plt.subplots(figsize=(12, 6.4), dpi=600)
ax.set_xlim(0, 12); ax.set_ylim(0, 6.4); ax.axis("off")

def box(x, y, w, h, text, fc, fs=9, tc="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.08",
                                linewidth=1.0, edgecolor="#444444", facecolor=fc))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs, color=tc)

def arrow(x1, y1, x2, y2, color="#444444"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=11, linewidth=1.0, color=color))

# 标题
ax.text(6, 6.18, "轻量联合网络结构（共享编码器，参数量 0.118M）",
        ha="center", va="center", fontsize=13, fontweight="bold")

# 图例/说明：左上角，避开右上角与解码器框
ax.text(0.25, 6.02, "DSConv：深度可分离卷积\n/2：下采样 2 倍\nx2：最近邻上采样 2 倍",
        ha="left", va="top", fontsize=8, color="#4A4A46",
        bbox=dict(boxstyle="round,pad=0.35", fc="#F5F3EC", ec="none"))

# ---- 编码器层 ----
box(0.3, 2.7, 1.7, 1.0, "Range view\n2 通道\n（距离、强度）", "#E6F1FB", fs=9)
enc = [(2.3, "E1\nDSConv\n32"), (3.7, "E2\nDSConv/2\n64"),
       (5.1, "E3\nDSConv/2\n128"), (6.5, "E4（瓶颈）\nDSConv/2\n256")]
for x, t in enc:
    box(x, 2.7, 1.2, 1.0, t, "#EEEDFE", fs=8.5)
# 【2026-11-30 GPT P1-5】LiteUNet 的 e4 即最深层，之后直接进 d3，
# 不存在独立瓶颈模块；旧版多画一个"瓶颈"框与代码不符。
arrow(2.0, 3.2, 2.3, 3.2)
for i in range(3):
    arrow(enc[i][0] + 1.2, 3.2, enc[i+1][0], 3.2)

# ---- 解码器层 ----
dec = [(7.2, "D3\nx2+跳连"), (5.7, "D2\nx2+跳连"), (4.3, "D1\nx2+跳连")]
for x, t in dec:
    box(x, 4.3, 1.3, 0.9, t, "#FAEEDA", fs=8.5)
box(2.4, 4.3, 1.7, 0.9, "分割头\n1×1 卷积\n20 类", "#FCEBEB", fs=8.5)

# E4（瓶颈）-> D3（右上引到解码器）
arrow(7.7, 3.5, 7.85, 4.3, color="#888780")
# 解码器右到左
arrow(7.2, 4.75, 7.0, 4.75)
arrow(5.7, 4.75, 5.6, 4.75)
# D1 -> 分割头
arrow(4.3, 4.75, 4.1, 4.75)

# ---- 不确定性副头（底部，绿色箭头绕过编码器）----
box(0.3, 0.6, 3.0, 1.2, "不确定性副头\n自蒸馏熵 → s\n（训练期软加权 & 推理期拒判）", "#E1F5EE", fs=8.5)
arrow(4.95, 4.3, 3.3, 1.3, color="#1D9E75")

# 底部注释
ax.text(6, 0.22, "注：分割头与不确定性副头共享同一编码器；副头在抽检判据 0.356<0.80 触发降级后启用。",
        ha="center", va="center", fontsize=8, color="#5F5E5A")

plt.tight_layout()
plt.savefig(OUT, bbox_inches="tight", facecolor="white")
plt.close()
print("fig1 →", OUT)
