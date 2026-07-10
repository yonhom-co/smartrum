"""光谱图渲染：原始/本底/净谱 + 峰标注。

输出 300dpi PNG 供报告嵌入与 UI 预览。matplotlib Agg 后端（无显示依赖）。
中性专业配色，峰标注做简单纵向避让。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")  # noqa: E402
# CJK 字体回退：标题/图例含中文，DejaVu Sans 缺字形会乱码。
# 列出常见 CJK 字体，matplotlib 取首个可用项；无 CJK 环境退回 DejaVu Sans。
matplotlib.rcParams["font.sans-serif"] = [
    "Arial Unicode MS", "PingFang SC", "Heiti TC", "STHeiti",
    "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import numpy as np

from smartrum.models import ElementAssignment, Peak, Spectrum

# 中性配色（明色背景）
_C_ORIG = "#9aa4b2"  # 原始谱（灰）
_C_BASE = "#c44e52"  # 本底（红虚线）
_C_NET = "#2c3e50"   # 净谱（深）
_C_PEAK = "#4c72b0"
_C_TEXT = "#1a1a1a"


def render_spectrum(
    spectrum: Spectrum,
    baseline: Optional[np.ndarray] = None,
    peaks: Optional[list[Peak]] = None,
    assignments: Optional[list[ElementAssignment]] = None,
    out_path: str | Path = "spectrum.png",
    title: Optional[str] = None,
    dpi: int = 300,
    energy_offset_applied: float = 0.0,
) -> Path:
    """渲染光谱图。

    Args:
        spectrum: 光谱。
        baseline: 本底（可选，画虚线）。
        peaks: 识别峰（画竖线 + 标注）。
        assignments: 元素归属（标注文字用元素符号）。
        out_path: 输出 PNG 路径。
        energy_offset_applied: 归属用的能量 offset（标注里说明）。
    """
    e = spectrum.energy_np
    c = spectrum.counts_np
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))

    # 原始谱
    ax.plot(e, c, color=_C_ORIG, lw=0.8, label="原始", zorder=2)
    # 本底
    if baseline is not None:
        ax.plot(e, np.asarray(baseline, float), color=_C_BASE, lw=1.0,
                ls="--", label="本底", zorder=3)
        net = np.clip(c - np.asarray(baseline, float), 0, None)
        ax.plot(e, net, color=_C_NET, lw=0.7, label="净谱", zorder=2.5)
    else:
        net = c

    # 峰标注
    if peaks:
        asgn_map: dict[int, ElementAssignment] = {
            a.peak_idx: a for a in (assignments or [])
        }
        # 按能量排，简单上下交错避让
        sorted_peaks = sorted(peaks, key=lambda p: p.center_kev)
        for k, pk in enumerate(sorted_peaks):
            if pk.height <= 0:
                continue
            ax.axvline(pk.center_kev, color=_C_PEAK, lw=0.4, alpha=0.4, zorder=1)
            a = asgn_map.get(pk.index)
            if a and a.element:
                label = f"{a.element}\n{a.line}"
                y = pk.height * (1.02 + 0.05 * (k % 2))  # 交错
                # 用净谱峰高做标注上限
                y_top = float(net.max()) * 1.05
                y = min(pk.height * 1.05, y_top) if baseline is not None else y
                ax.annotate(
                    label,
                    xy=(pk.center_kev, pk.height),
                    xytext=(pk.center_kev, y * 1.0),
                    fontsize=6,
                    ha="center", va="bottom",
                    color=_C_TEXT,
                    zorder=5,
                )

    ax.set_xlabel("Energy (keV)")
    ax.set_ylabel(f"Counts ({spectrum.unit})")
    ax.set_title(title or f"光谱图 — {spectrum.sample_id}")
    ax.set_xlim(float(e[0]), float(e[-1]))
    # 纵坐标：线性、从 0 起、每格 10000（PDF 可读性）
    _cmax = float(c.max())
    _top = max(10000.0, float(np.ceil(_cmax * 1.02 / 10000.0)) * 10000.0)
    ax.set_ylim(0, _top)
    ax.set_yticks(np.arange(0, _top + 1, 10000))
    ax.ticklabel_format(style="plain", axis="y")
    ax.legend(loc="upper right", fontsize=7, framealpha=0.9)
    ax.grid(True, which="both", ls=":", alpha=0.3)
    fig.tight_layout()

    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return out_path


__all__ = ["render_spectrum"]
