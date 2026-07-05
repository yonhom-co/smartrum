"""峰识别：在净谱上 find_peaks + 高斯拟合，输出 Peak 列表。

确定性：同一输入两次结果完全一致（不依赖随机）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, peak_widths

from smartrum.models import Peak


def _gaussian(x, A, mu, sigma, off):
    return A * np.exp(-0.5 * ((x - mu) / sigma) ** 2) + off


@dataclass
class DetectParams:
    prominence_sigma: float = 5.0  # prominence = noise_std * N
    min_snr: float = 3.0
    min_distance_kev: float = 0.15
    fwhm_floor_kev: float = 0.08  # 拟合失败/异常时的下限
    fwhm_cap_kev: float = 0.6  # 上限（避免误并宽峰）


def estimate_noise_std(net: np.ndarray, window: int = 31) -> np.ndarray:
    """逐点噪声估计：滑动窗内的 MAD（中值绝对偏差），抗峰污染。"""
    from scipy.ndimage import median_filter

    n = net.size
    if n == 0:
        return np.zeros(0)
    med = median_filter(net, size=window, mode="nearest")
    resid = net - med
    # 滑动 MAD
    absr = np.abs(resid)
    mad = median_filter(absr, size=window, mode="nearest")
    sigma = 1.4826 * mad
    # 兜底常量
    floor = max(1.0, 0.01 * float(np.median(net)))
    sigma = np.maximum(sigma, floor)
    return sigma


def detect_peaks(
    energy: np.ndarray,
    counts: np.ndarray,
    baseline: np.ndarray,
    params: DetectParams | None = None,
) -> list[Peak]:
    """在净谱上识别峰。

    Args:
        energy: keV 轴（升序等间距）。
        counts: 原始计数。
        baseline: estimate_baseline 输出。
        params: 检测参数。

    Returns:
        list[Peak]，按 center_kev 升序。
    """
    p = params or DetectParams()
    e = np.asarray(energy, float)
    y = np.asarray(counts, float)
    b = np.asarray(baseline, float)
    net = np.clip(y - b, 0, None)

    if e.size < 5:
        return []

    step = float(np.median(np.diff(e))) if e.size > 1 else 1.0
    min_dist_ch = max(1, int(round(p.min_distance_kev / step)))

    sigma = estimate_noise_std(net)
    noise_med = float(np.median(sigma))
    prominence = max(noise_med * p.prominence_sigma, 1.0)

    idx, props = find_peaks(net, prominence=prominence, distance=min_dist_ch)

    # 峰宽（FWHM），keV
    widths_samples, _, _, _ = peak_widths(net, idx, rel_height=0.5)
    widths_kev = widths_samples * step

    peaks: list[Peak] = []
    for k, i in enumerate(idx):
        height = float(net[i])
        local_noise = float(sigma[i])
        snr = height / local_noise if local_noise > 0 else 0.0
        if snr < p.min_snr:
            continue

        fwhm = float(widths_kev[k]) if k < len(widths_kev) else p.fwhm_floor_kev
        fwhm = min(max(fwhm, p.fwhm_floor_kev), p.fwhm_cap_kev)

        # 高斯拟合得 area、精修 center/height
        center, fit_height, area, fit_fwhm = _fit_gaussian(e, net, i, fwhm, step)
        if fit_fwhm and p.fwhm_floor_kev <= fit_fwhm <= p.fwhm_cap_kev:
            fwhm = fit_fwhm

        # net_counts：峰积分 - 窗内本底（已在 net 内扣除，直接积分净高斯）
        # 用拟合面积更稳；拟合失败用宽度*高
        net_counts = area if area > 0 else float(height * fwhm / 0.3989)  # FWHM=2.355σ

        peaks.append(
            Peak(
                index=int(i),
                center_kev=round(center, 5),
                height=round(fit_height or height, 4),
                fwhm_kev=round(fwhm, 5),
                area=round(max(area, 0.0), 4),
                net_counts=round(max(net_counts, 0.0), 4),
                snr=round(snr, 3),
                local_noise_std=round(local_noise, 4),
            )
        )

    peaks.sort(key=lambda pk: pk.center_kev)
    return peaks


def _fit_gaussian(e, net, idx, fwhm0, step):
    """在峰附近拟合高斯，返回 (center, height, area, fwhm)。失败返回 (0,0,0,0)。"""
    sigma0 = max(fwhm0 / 2.355, step)
    # 窗口 ±3σ
    half = max(int(round(3 * sigma0 / step)), 3)
    lo = max(0, idx - half)
    hi = min(len(e), idx + half + 1)
    if hi - lo < 5:
        return float(e[idx]), float(net[idx]), 0.0, 0.0
    x = e[lo:hi]
    yv = net[lo:hi]
    A0 = float(net[idx])
    mu0 = float(e[idx])
    try:
        popt, _ = curve_fit(
            _gaussian, x, yv,
            p0=[A0, mu0, sigma0, 0.0],
            bounds=([0, mu0 - 3 * step, step * 0.3, -abs(A0)],
                    [A0 * 3 + 1, mu0 + 3 * step, sigma0 * 6, abs(A0) + 1]),
            maxfev=4000,
        )
        A, mu, sigma, off = popt
        sigma = abs(sigma)
        height = A
        fwhm = 2.3548 * sigma
        area = A * sigma * np.sqrt(2 * np.pi)
        return float(mu), float(height), float(area), float(fwhm)
    except Exception:
        return float(e[idx]), float(net[idx]), 0.0, 0.0


__all__ = ["DetectParams", "detect_peaks", "estimate_noise_std"]
