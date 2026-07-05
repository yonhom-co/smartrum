"""本底扣除：SNIP 算法（Statistical Nonlinear Iterative Peak-clipping）。

XRF 标配本底方法。LDR 算子 + 对称削峰窗口。
参考：Ryan et al. 1988, SNIP background 谱估计。
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def _ldr(signal: np.ndarray, scaling: str = "sqrt") -> np.ndarray:
    """LDR (Log-Log-Sqrt) 变换，削弱大峰对小本底的影响。"""
    s = np.clip(signal, 0, None)
    if scaling == "sqrt":
        return np.sqrt(s)
    if scaling == "log":
        # log(log(sqrt(x)+1)+1)
        return np.log(np.log(np.sqrt(s + 1) + 1) + 1)
    return s  # linear


def _inv_ldr(transformed: np.ndarray, scaling: str = "sqrt") -> np.ndarray:
    if scaling == "sqrt":
        return np.square(transformed)
    if scaling == "log":
        # 正: t = log(log(sqrt(x+1)+1)+1)  =>  x = (exp(exp(t)-1)-1)^2 - 1
        inner = np.exp(np.exp(transformed) - 1) - 1
        return np.square(inner) - 1
    return transformed


def estimate_baseline(
    counts: np.ndarray,
    iterations: Optional[int] = None,
    scaling: str = "log",
    smooth_window: Optional[int] = None,
) -> np.ndarray:
    """SNIP 本底估计。

    Args:
        counts: 原始计数。
        iterations: 削峰窗口半宽 m。默认按谱长自适应 = n//18（典型 4096 通道
            用 ~227；窗口需远大于峰 FWHM，才能保留缓变连续本底而不削平它）。
        scaling: LDR 变换类型 ('log'/'sqrt'/'linear')。log 对宽动态范围最好。
        smooth_window: 估计后滑动中值平滑窗（None=自适应 n//64，奇数）。

    Returns:
        baseline: 与 counts 等长（≥0，且 ≤ 原始）。

    Notes:
        SNIP 标准实现：从小窗口到大窗口迭代削峰（先除窄峰，再除宽结构），
        每步 a[i]=min(v[i], (v[i-p]+v[i+p])/2)。这样缓变本底被保留，
        只削掉凸起的峰。LDR 变换压低大峰对宽本底的拉拽。
    """
    from scipy.ndimage import median_filter

    y = np.asarray(counts, dtype=float)
    if y.ndim != 1:
        raise ValueError("counts 必须为一维数组")
    n = y.size
    if n == 0:
        return y.copy()

    if iterations is None:
        iterations = max(40, n // 18)

    v = _ldr(y, scaling)
    # 小窗口→大窗口：标准 SNIP
    for p in range(1, iterations + 1):
        if 2 * p >= n:
            break
        a = v.copy()
        left = v[: n - 2 * p]
        right = v[2 * p:]
        center = v[p : n - p]
        a[p : n - p] = np.minimum(center, 0.5 * (left + right))
        v = a

    base = _inv_ldr(v, scaling)
    base = np.clip(base, 0, None)

    # 平滑残留锯齿
    if smooth_window is None:
        smooth_window = max(5, n // 64)
    if smooth_window % 2 == 0:
        smooth_window += 1
    if 3 <= smooth_window < n:
        base = median_filter(base, size=smooth_window, mode="nearest")

    base = np.minimum(base, np.clip(y, 0, None))
    return base


def net_spectrum(counts: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    """净谱 = counts - baseline，clip 到非负。"""
    return np.clip(np.asarray(counts, float) - np.asarray(baseline, float), 0, None)


__all__ = ["estimate_baseline", "net_spectrum"]
