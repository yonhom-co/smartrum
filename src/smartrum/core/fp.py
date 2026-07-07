"""FP（Fundamental Parameters）物理引擎 —— 阶段 7 第一步。

正向建模：给定样品结构（元素质量分数）+ 仪器参数，用 Sherman 方程的**一次激发项**
计算各荧光谱线的相对强度。物理量取 xraylib（光致电离截面 CS_FluorLine_Kissel、
质量衰减 CS_Total、线能/边能）。

v1 限制（刻意简化，先验证物理正确性）：
- 单层 bulk（thickness_um=0）；多层/厚度Beer-Lambert 留阶段 10。
- 仅一次激发（primary）；二次激发（secondary enhancement）留阶段 10。
- 管谱用 Kramers 连续谱近似（无特征线、无滤片）。
- 探测器效率作为全局系数省略（不影响相对强度/反演）。

强度为相对值（任意单位）—— 同一仪器/样品内可比、用于反演拟合；不做绝对定标。
"""

from __future__ import annotations

import math
import warnings
from typing import Iterable

import numpy as np
import xraylib
from scipy.integrate import IntegrationWarning, quad
from scipy.optimize import least_squares

from smartrum.core.elements import symbol_to_z
from smartrum.models import Layer, Structure

# 良性：Sherman 积分在吸收边处不连续，quad 偶发 roundoff/未达容差告警；
# 物理正确性由 tests/test_fp.py 验证（线能/Kβ-Kα 比/吸收趋势/激发阈值），值可信。
warnings.filterwarnings("ignore", category=IntegrationWarning)

# K 系谱线 → K 壳层；其余按 L3 近似（v1）
_K_LINES = {
    xraylib.KA1_LINE, xraylib.KA2_LINE, xraylib.KB1_LINE, xraylib.KB2_LINE,
}


def _shell_for_line(line: int) -> int:
    return xraylib.K_SHELL if line in _K_LINES else xraylib.L3_SHELL


def primary_flux(E_kev: float, tube_kv: float) -> float:
    """Kramers 连续谱：Φ(E) ∝ (E0 − E) / E²，E ∈ (0, E0)；其余 0。

    任意单位（绝对通量需管电流/靶材特征线，v1 不做）。"""
    if E_kev <= 0.0 or E_kev >= tube_kv:
        return 0.0
    return (tube_kv - E_kev) / (E_kev * E_kev)


def production_crosssection(z: int, line: int, E_kev: float) -> float:
    """产线截面 CS_FluorLine_Kissel（cm²/g）—— 含光致电离×荧光产额×辐射率×级联。

    激发能低于吸收边时 xraylib 抛 ValueError，返回 0。"""
    if E_kev <= 0.0:
        return 0.0
    try:
        return float(xraylib.CS_FluorLine_Kissel(z, line, E_kev))
    except ValueError:
        return 0.0


def mass_attenuation(composition: dict[int, float], E_kev: float) -> float:
    """混合物质量衰减系数 μ/ρ（cm²/g）：混合规则 Σ Cᵢ·CS_Total(Zᵢ, E)。"""
    if not composition or E_kev <= 0.0:
        return 0.0
    return sum(c * float(xraylib.CS_Total(z, E_kev))
               for z, c in composition.items() if c > 0)


def forward_model(structure, instrument, lines: Iterable[tuple[int, int]]) -> dict[tuple[int, int], float]:
    """正向建模：结构 + 仪器 → 各谱线相对强度。

    Sherman 一次激发（bulk）：

        Iᵢ = Cᵢ · ∫_{E_edge}^{E_tube} Φ(E)·τᵢ(E) / (μ(E)/sinα + μ(E_line)/sinβ) dE

    Args:
        structure: Structure，取 layers[0].composition（元素符号→质量分数）。
        instrument: InstrumentParams（tube_kv / 入射角 / 出射角）。
        lines: 待算谱线 [(Z, xraylib 线宏)，如 (26, xraylib.KA1_LINE)]。

    Returns:
        {(Z, line): 相对强度}。激发不了（线能≥管压/低于边）返回 0。
    """
    if not structure.layers:
        return {}
    comp = {symbol_to_z(sym): float(c)
            for sym, c in structure.layers[0].composition.items() if c > 0}
    sin_in = math.sin(math.radians(instrument.incidence_deg)) or 1e-6
    sin_out = math.sin(math.radians(instrument.takeoff_deg)) or 1e-6
    kv = instrument.tube_kv

    out: dict[tuple[int, int], float] = {}
    for z, line in lines:
        e_line = float(xraylib.LineEnergy(z, line))
        edge = float(xraylib.EdgeEnergy(z, _shell_for_line(line)))
        if edge >= kv:  # 管压不足以激发该壳层
            out[(z, line)] = 0.0
            continue
        c_z = comp.get(z, 0.0)
        if c_z <= 0.0:
            out[(z, line)] = 0.0
            continue
        mu_out = mass_attenuation(comp, e_line)

        def integrand(E: float) -> float:
            flux = primary_flux(E, kv)
            sigma = production_crosssection(z, line, E)
            if flux <= 0.0 or sigma <= 0.0:
                return 0.0
            mu_in = mass_attenuation(comp, E)
            denom = mu_in / sin_in + mu_out / sin_out
            return flux * sigma / denom if denom > 0 else 0.0

        # 闭包捕获 z/line/e_line（quad 调用时不传参）
        # 收集基体元素的吸收边（落在积分区间内）—— quad 在边处分割，避免不连续告警/精度损失
        breaks = []
        for zc in comp:
            for shell in (xraylib.K_SHELL, xraylib.L3_SHELL):
                try:
                    eb = float(xraylib.EdgeEnergy(zc, shell))
                except ValueError:
                    continue
                if edge < eb < kv:
                    breaks.append(eb)
        val, _ = quad(integrand, edge, kv, limit=100, points=sorted(set(breaks)),
                      epsabs=1e-9, epsrel=1e-3)
        out[(z, line)] = max(0.0, c_z * val)
    return out


__all__ = [
    "forward_model",
    "invert",
    "mass_attenuation",
    "primary_flux",
    "production_crosssection",
]


def invert(measured: dict[tuple[int, int], float], z_list: Iterable[int],
           instrument, *, initial_guess: dict[str, float] | None = None,
           max_nfev: int | None = None, return_nfev: bool = False):
    """反演：测得谱线相对强度 + 元素集 + 仪器 → 结构（元素质量分数）。

    用 least_squares（Levenberg-Marquardt, TRF 有界）拟合：
      变量 = [x_1, …, x_n, scale]；Cᵢ = xᵢ/Σx（softmax，自动 C≥0、和=1）；
      残差 = (scale·forward(C)[line] − measured[line]) / max(measured, ε)（相对残差，等权各线）。
    scale 拟合 forward 的任意单位（Kramers 连续谱无绝对定标）。

    Args:
        measured: {(Z, line): 相对强度}（须与 instrument 同源，如来自 forward_model）。
        z_list: 元素 Z 列表（待反演元素集）。
        instrument: InstrumentParams（须与 measured 同仪器）。
        initial_guess: LLM 给的初值 {元素符号: 粗质量分数}（阶段 8：AI 加速 FP）；
            缺失元素用等量，整体归一。None → 等量起点。
        max_nfev: 最大函数求值数；None=200·(n+1)。
        return_nfev: True 时返回 (Structure, nfev)，便于比较收敛代价。

    Returns:
        Structure（单层 bulk，composition 为质量分数，归一到 1）。
    """
    lines = list(measured.keys())
    zs = list(dict.fromkeys(z_list))
    n = len(zs)
    if n == 0 or not lines:
        struct = Structure(layers=[Layer(composition={})])
        return (struct, 0) if return_nfev else struct
    sym = {z: xraylib.AtomicNumberToSymbol(z) for z in zs}
    meas = np.array([max(float(measured[k]), 1e-15) for k in lines], float)

    def comp_of(x: np.ndarray) -> dict[str, float]:
        x = np.maximum(x, 1e-12)
        c = x / x.sum()
        return {sym[z]: float(c[i]) for i, z in enumerate(zs)}

    def residuals(p: np.ndarray) -> np.ndarray:
        comp = comp_of(p[:n])
        fwd = forward_model(Structure(layers=[Layer(composition=comp)]), instrument, lines)
        scale = p[n]
        return (scale * np.array([fwd[k] for k in lines], float) - meas) / meas

    # 初值：LLM initial_guess 优先（缺失元素等量），否则等量
    if initial_guess:
        x0 = np.array([max(float(initial_guess.get(sym[z], 1.0 / n)), 1e-9)
                       for z in zs], float)
    else:
        x0 = np.ones(n)
    p0 = np.concatenate([x0, [meas.max() if meas.max() > 0 else 1.0]])
    lo = np.concatenate([np.zeros(n), [1e-12]])
    hi = np.full(n + 1, np.inf)
    res = least_squares(residuals, p0, bounds=(lo, hi),
                        max_nfev=max_nfev or 200 * (n + 1))
    struct = Structure(layers=[Layer(composition=comp_of(res.x[:n]))])
    return (struct, res.nfev) if return_nfev else struct
