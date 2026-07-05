"""表格解析：xlsx/xls/csv → Spectrum。

自动识别两列：energy（含 energy/kev/能量）+ counts（含 events/counts/intensity/计数）。
sheet 名/文件名作 sample_id 兜底。

U#1：verify_energy_axis —— 用已知谱线反推 gain，校验能量轴可信度。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from smartrum.models import DataSource, Spectrum

# 已知谱线（keV），用于能量轴自检：找到峰后反推 gain
_KNOWN_LINES_KEV = {
    "Ca_Ka": 3.692,
    "Ti_Ka": 4.511,
    "Cr_Ka": 5.415,
    "Mn_Ka": 5.898,
    "Fe_Ka": 6.404,
    "Co_Ka": 6.930,
    "Ni_Ka": 7.478,
    "Cu_Ka": 8.048,
    "Zn_Ka": 8.639,
    "Pb_La": 10.550,
    "As_Ka": 10.544,
    "Mo_Ka": 17.479,
    "Rh_Ka": 20.216,
}

# 表头匹配（小写）：energy / counts
_ENERGY_PATTERNS = [
    r"energy",
    r"kev",
    r"能量",
    r"ev$",
    r"^e\s*$",
]
_COUNTS_PATTERNS = [
    r"events?",
    r"counts?",
    r"intensity",
    r"cps",
    r"计数",
    r"^y\s*$",
]


def _match_col(name: str, patterns: list[str]) -> bool:
    n = str(name).strip().lower()
    return any(re.search(p, n) for p in patterns)


def _pick_columns(columns: list[str]) -> tuple[Optional[str], Optional[str]]:
    """从列名里挑出 energy 列与 counts 列。"""
    energy_col = next((c for c in columns if _match_col(c, _ENERGY_PATTERNS)), None)
    counts_col = next((c for c in columns if _match_col(c, _COUNTS_PATTERNS)), None)
    return energy_col, counts_col


def _read_any(path: Path) -> pd.DataFrame:
    """读 xlsx/xls/csv，返回单 DataFrame。多 sheet 取第一个非空。"""
    suf = path.suffix.lower()
    if suf in {".xlsx", ".xls"}:
        xls = pd.read_excel(path, sheet_name=None, engine="openpyxl" if suf == ".xlsx" else None)
        # 取行数最多的 sheet
        name, df = max(xls.items(), key=lambda kv: kv[1].shape[0])
        df.attrs["sheet_name"] = name
        return df
    if suf == ".csv":
        df = pd.read_csv(path)
        df.attrs["sheet_name"] = path.stem
        return df
    raise ValueError(f"不支持的表格格式: {suf}")


def _clean_numeric(series: pd.Series) -> np.ndarray:
    """强制数值、丢非数、转 float。"""
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)


def verify_energy_axis(energy: np.ndarray, counts: np.ndarray) -> tuple[bool, float]:
    """U#1：能量轴可信性校验。

    思路：在谱上找若干强峰位置，假设它们对应已知谱线中最接近的一组，
    反推线性 gain/offset 拟合，得到残差。残差中位数 > 0.1 keV 视为未标定。

    返回 (energy_uncalibrated, residual_median_kev)。
    """
    from scipy.signal import find_peaks

    e = np.asarray(energy, float)
    c = np.asarray(counts, float)
    if e.size < 50:
        return False, 0.0

    net = np.clip(c - np.percentile(c, 10), 0, None)
    prom = max(np.std(net) * 3, 0.05 * net.max())
    idx, _ = find_peaks(net, prominence=prom, distance=max(1, int(0.1 * len(net))))
    if len(idx) < 2:
        # 峰太少无法校验，保守认为可信
        return False, 0.0
    peak_e = e[idx]

    # 每个 peak 找最近的已知线
    known = np.array(sorted(_KNOWN_LINES_KEV.values()))
    matched = []
    for pe in peak_e:
        j = int(np.argmin(np.abs(known - pe)))
        if abs(known[j] - pe) < 1.5:  # 粗匹配窗
            matched.append((pe, known[j]))
    if len(matched) < 2:
        return False, 0.0
    obs = np.array([m[0] for m in matched])
    ref = np.array([m[1] for m in matched])
    # 线性拟合 obs = a*ref + b（理想 a≈1,b≈0）
    a, b = np.polyfit(ref, obs, 1)
    resid = np.abs(a * ref + b - obs)
    med = float(np.median(resid))
    uncalibrated = med > 0.1
    return uncalibrated, med


def load_tabular(path: str | Path) -> Spectrum:
    """读 xlsx/xls/csv → Spectrum。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    df = _read_any(path)
    if df.shape[1] < 2:
        raise ValueError(f"数据列不足 2 列: {path}")

    energy_col, counts_col = _pick_columns(list(df.columns))
    # 兜底：如果没匹配上，取前两列，第一列 energy 第二列 counts
    if energy_col is None or counts_col is None:
        cols = list(df.columns)
        energy_col = energy_col or cols[0]
        counts_col = counts_col or cols[1]

    energy = _clean_numeric(df[energy_col])
    counts = _clean_numeric(df[counts_col])

    mask = np.isfinite(energy) & np.isfinite(counts)
    energy, counts = energy[mask], counts[mask]

    order = np.argsort(energy)
    energy, counts = energy[order], counts[order]

    if energy.size == 0:
        raise ValueError(f"无有效数值行: {path}")

    sample_id = str(df.attrs.get("sheet_name") or path.stem)

    uncalibrated, resid = verify_energy_axis(energy, counts)

    # 通道→能量线性参数（首尾两点）
    gain = float((energy[-1] - energy[0]) / max(1, energy.size - 1))
    offset = float(energy[0])

    return Spectrum(
        sample_id=sample_id,
        energy_kev=energy.tolist(),
        counts=counts.tolist(),
        source=DataSource.TABULAR,
        energy_uncalibrated=uncalibrated,
        energy_offset=offset,
        energy_gain=gain,
        notes=f"energy_axis_residual_kev={resid:.4f}" if uncalibrated else "",
    )


__all__ = ["load_tabular", "verify_energy_axis"]
