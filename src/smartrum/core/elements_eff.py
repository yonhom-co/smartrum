"""探测器效率与灵敏度因子（U#7）。

探测器效率 η(E) 决定"测得强度"与"理论谱线强度"的比例关系，随能量剧烈变化——
低能区（Na/Mg）Si 探测器几乎看不见，裸理论灵敏度归一会让轻元素浓度系统偏低数倍。

η(E) = 传输(窗口+死层+空气) × Si 吸收(体区)

为避免依赖具体探测器几何，用解析模型：
- Si 体区吸收：1 - exp(-μ_Si(E) * t_Si)，t_Si=0.45 cm（典型 SDD）
- Be 窗吸收：exp(-μ_Be(E) * t_Be)，t_Be=0.0025 cm
- Si 死层吸收：exp(-μ_Si(E) * t_dead)，t_dead=0.0001 cm
- 空气（可选）：exp(-μ_air(E) * d)，d=1 cm，约略

μ 用 xraylib 的 CS_Total（质量衰减系数 cm²/g）× 密度。
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import xraylib

from smartrum.models import DetectorType

# 密度 g/cm³
_RHO = {
    "Si": 2.33,
    "Be": 1.848,
    "air": 0.001225,
}

# 默认厚度（cm）
_THICK_SDD = {"si_body": 0.045, "be_window": 0.0025, "si_dead": 0.0001, "air": 1.0}
_THICK_SIPIN = {"si_body": 0.030, "be_window": 0.0012, "si_dead": 0.0002, "air": 1.0}


def _mass_atten(symbol: str, E_kev: float) -> float:
    """质量衰减系数 cm²/g。"""
    try:
        z = xraylib.SymbolToAtomicNumber(symbol)
        return float(xraylib.CS_Total(z, E_kev))
    except Exception:
        return 0.0


@lru_cache(maxsize=8)
def _air_composite_atten(E_kev: float) -> float:
    """空气质量衰减系数（N/O/Ar 加权近似）。"""
    # 体积比 N2 78% O2 21% Ar 1%
    parts = [("N", 0.755, 14.007), ("O", 0.232, 15.999), ("Ar", 0.013, 39.948)]
    mu = 0.0
    for sym, wf, _ in parts:
        mu += wf * _mass_atten(sym, E_kev)
    return mu


def detector_efficiency(E_kev: float, detector: DetectorType = DetectorType.SDD) -> float:
    """相对探测器效率 η(E)（无纲，0–1）。"""
    E = max(float(E_kev), 0.05)
    th = _THICK_SDD if detector == DetectorType.SDD else _THICK_SIPIN

    mu_si = _mass_atten("Si", E)
    mu_be = _mass_atten("Be", E)
    mu_air = _air_composite_atten(E)

    # Si 体区吸收概率
    abs_si = 1.0 - np.exp(-mu_si * _RHO["Si"] * th["si_body"])
    # 窗口/死层/空气透过率
    t_be = np.exp(-mu_be * _RHO["Be"] * th["be_window"])
    t_dead = np.exp(-mu_si * _RHO["Si"] * th["si_dead"])
    t_air = np.exp(-mu_air * _RHO["air"] * th["air"])

    eta = abs_si * t_be * t_dead * t_air
    return float(max(eta, 1e-6))


__all__ = ["detector_efficiency"]
