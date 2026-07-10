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
    "forward_model_multilayer",
    "invert",
    "invert_multilayer",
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


# --------------------------------------------------------------------------- #
# 多层 FP（阶段 10）：Beer-Lambert 层间吸收 + 多层反演（仅一次激发，v1）
# 单层（layers[0] 且 thickness_um=0）等价上方 forward_model（保回归）。
# --------------------------------------------------------------------------- #
# 元素密度（g/cm³），体积加和性混合；缺省 8.0（典型金属）
_ELEM_DENSITY = {
    "Al": 2.70, "Si": 2.33, "P": 1.82, "S": 2.07, "K": 0.86, "Ca": 1.55,
    "Sc": 2.99, "Ti": 4.51, "V": 6.11, "Cr": 7.19, "Mn": 7.21, "Fe": 7.87,
    "Co": 8.90, "Ni": 8.91, "Cu": 8.96, "Zn": 7.14, "Ga": 5.91, "Ge": 5.32,
    "As": 5.73, "Se": 4.81, "Br": 3.12, "Rb": 1.53, "Sr": 2.64, "Y": 4.47,
    "Zr": 6.52, "Nb": 8.57, "Mo": 10.28, "Rh": 12.41, "Pd": 12.02, "Ag": 10.49,
    "Cd": 8.65, "In": 7.31, "Sn": 7.27, "Sb": 6.68, "Te": 6.24, "I": 4.93,
    "Cs": 1.93, "Ba": 3.51, "La": 6.16, "W": 19.25, "Re": 21.02, "Os": 22.59,
    "Ir": 22.56, "Pt": 21.45, "Au": 19.32, "Hg": 13.53, "Tl": 11.85, "Pb": 11.34,
    "Bi": 9.78,
}


def _mixture_density(composition: dict[int, float]) -> float:
    """混合物密度（g/cm³），体积加和性近似 1/ρ=Σ wᵢ/ρᵢ；未知元素 ρ=8.0。"""
    if not composition:
        return 1.0
    inv = 0.0
    wsum = 0.0
    for z, w in composition.items():
        if w <= 0:
            continue
        sym = xraylib.AtomicNumberToSymbol(z)
        rho = _ELEM_DENSITY.get(sym, 8.0)
        inv += w / max(rho, 1e-6)
        wsum += w
    if inv <= 0 or wsum <= 0:
        return 1.0
    return wsum / inv  # 归一到质量分数和=1 的等效密度


def forward_model_multilayer(structure, instrument, lines: Iterable[tuple[int, int]]) -> dict[tuple[int, int], float]:
    """多层正向建模（Beer-Lambert 层间吸收，仅 primary）。

    每层 j 的发射 = Sherman 一次激发（层内）× 入射束穿过 0..j-1 的衰减 ×
    出射荧光穿过 0..j-1 的衰减；有限层含 (1-exp(-atten·ρ·t))，基底(thickness_um=0)半无限。
    单层（layers=[bulk]）等价 forward_model。

    Args:
        structure: Structure，layers 顶->底；基底 thickness_um=0。
        instrument: InstrumentParams。
        lines: [(Z, xraylib 线宏)]。

    Returns:
        {(Z, line): 相对强度}。
    """
    layers = structure.layers
    if not layers:
        return {}
    sin_in = math.sin(math.radians(instrument.incidence_deg)) or 1e-6
    sin_out = math.sin(math.radians(instrument.takeoff_deg)) or 1e-6
    kv = instrument.tube_kv

    # 每层预计算：comp(Z->frac) / 密度 / 厚度(cm) / 是否基底
    layer_info = []
    for lay in layers:
        comp = {symbol_to_z(sym): float(c) for sym, c in lay.composition.items() if c > 0}
        rho = _mixture_density(comp)
        t_um = float(lay.thickness_um or 0.0)
        layer_info.append((comp, rho, t_um * 1e-4, t_um <= 0.0))  # t_cm, is_substrate

    out: dict[tuple[int, int], float] = {}
    for z, line in lines:
        e_line = float(xraylib.LineEnergy(z, line))
        edge = float(xraylib.EdgeEnergy(z, _shell_for_line(line)))
        if edge >= kv:
            out[(z, line)] = 0.0
            continue

        # 吸收边断点（所有层元素）
        breaks = set()
        for comp, _, _, _ in layer_info:
            for zc in comp:
                for shell in (xraylib.K_SHELL, xraylib.L3_SHELL):
                    try:
                        eb = float(xraylib.EdgeEnergy(zc, shell))
                    except ValueError:
                        continue
                    if edge < eb < kv:
                        breaks.add(eb)

        total = 0.0
        for j, (comp_j, rho_j, t_cm_j, is_sub) in enumerate(layer_info):
            c_zj = comp_j.get(z, 0.0)
            if c_zj <= 0.0:
                continue
            mu_out_j = mass_attenuation(comp_j, e_line)

            # 出射衰减穿过 0..j-1（e_line 常数，积分外因子）
            out_atten = 1.0
            for k in range(j):
                comp_k, rho_k, t_cm_k, _ = layer_info[k]
                out_atten *= math.exp(-mass_attenuation(comp_k, e_line) * rho_k * t_cm_k / sin_out)

            def incoming_atten(E: float, _j: int = j) -> float:
                s = 0.0
                for k in range(_j):
                    comp_k, rho_k, t_cm_k, _ = layer_info[k]
                    s += mass_attenuation(comp_k, E) * rho_k * t_cm_k / sin_in
                return math.exp(-s)

            def integrand(E: float) -> float:
                flux = primary_flux(E, kv)
                sigma = production_crosssection(z, line, E)
                if flux <= 0.0 or sigma <= 0.0:
                    return 0.0
                atten = mass_attenuation(comp_j, E) / sin_in + mu_out_j / sin_out
                if atten <= 0:
                    return 0.0
                factor = (1.0 / atten) if is_sub else \
                    ((1.0 - math.exp(-atten * rho_j * t_cm_j)) / atten)
                return flux * sigma * incoming_atten(E) * factor

            val, _ = quad(integrand, edge, kv, limit=100,
                          points=sorted(breaks), epsabs=1e-9, epsrel=1e-3)
            total += c_zj * out_atten * val
        out[(z, line)] = max(0.0, total)
    return out


def invert_multilayer(
    measured: dict[tuple[int, int], float],
    layer_elements: list[list[str]],
    instrument,
    *,
    initial_guess: dict[str, float] | None = None,
    thickness_bounds: tuple[float, float] = (0.01, 50.0),
    max_nfev: int | None = None,
    return_nfev: bool = False,
    return_diag: bool = False,
):
    """多层反演：测得强度 + 每层元素归属 + 仪器 -> Structure（多层）。

    least_squares（TRF 有界）：变量 = 每层 softmax 成分 + 顶层/中间层厚度（基底半无限）+ scale。
    每层元素集固定（来自 layer_elements），元素归属先验良态化。

    Args:
        measured: {(Z,line): 相对强度}。
        layer_elements: 顶->底，每层元素符号列表（来自 LayerSpec）。
        instrument: InstrumentParams。
        initial_guess: LLM 元素粗浓度 {符号: frac}（按元素归属分到对应层作初值）。
        thickness_bounds: 厚度拟合范围（μm）。
    """
    lines = list(measured.keys())
    layers_spec = [list(le) for le in layer_elements]
    n_layers = len(layers_spec)
    if n_layers == 0 or not lines:
        struct = Structure(layers=[Layer(composition={})])
        return (struct, 0) if return_nfev else struct

    layer_zs = [[symbol_to_z(sym) for sym in le] for le in layers_spec]
    n_per_layer = [len(zs) for zs in layer_zs]
    n_thickness = n_layers - 1  # 基底不拟合
    meas = np.array([max(float(measured[k]), 1e-15) for k in lines], float)

    # 变量布局：[层0成分, 层1成分, ..., 厚度(n_thickness), scale]
    offsets = []
    o = 0
    for n in n_per_layer:
        offsets.append((o, o + n))
        o += n
    th_off = o
    scale_off = th_off + n_thickness
    n_vars = scale_off + 1

    def build_structure(p: np.ndarray) -> Structure:
        layers = []
        for li, zs in enumerate(layer_zs):
            s, e = offsets[li]
            x = np.maximum(p[s:e], 1e-12)
            tot = x.sum()
            c = x / tot if tot > 0 else np.full(len(zs), 1.0 / max(len(zs), 1))
            comp = {xraylib.AtomicNumberToSymbol(z): float(c[i]) for i, z in enumerate(zs)}
            t_um = float(p[th_off + li]) if li < n_thickness else 0.0  # 基底半无限
            layers.append(Layer(composition=comp, thickness_um=t_um))
        return Structure(layers=layers)

    def residuals(p: np.ndarray) -> np.ndarray:
        fwd = forward_model_multilayer(build_structure(p), instrument, lines)
        scale = p[scale_off]
        return (scale * np.array([fwd[k] for k in lines], float) - meas) / meas

    # 初值：每层等量成分（initial_guess 按元素映射并归一），厚度取 bounds 中点，scale=meas.max
    p0: list[float] = []
    for li, zs in enumerate(layer_zs):
        s, e = offsets[li]
        n = len(zs)
        row = [1.0 / n] * n if n > 0 else []
        if initial_guess:
            for i, z in enumerate(zs):
                sym = xraylib.AtomicNumberToSymbol(z)
                row[i] = max(float(initial_guess.get(sym, 1.0 / max(n, 1))), 1e-9)
            tot = sum(row)
            if tot > 0:
                row = [v / tot for v in row]
        p0.extend(row)
    p0.extend([0.5 * (thickness_bounds[0] + thickness_bounds[1])] * n_thickness)
    p0.append(float(meas.max()) if meas.max() > 0 else 1.0)
    p0_arr = np.array(p0, float)

    lo: list[float] = []
    for n in n_per_layer:
        lo.extend([0.0] * n)
    lo.extend([thickness_bounds[0]] * n_thickness)
    lo.append(1e-12)
    hi: list[float] = []
    for n in n_per_layer:
        hi.extend([np.inf] * n)
    hi.extend([thickness_bounds[1]] * n_thickness)
    hi.append(np.inf)

    res = least_squares(residuals, p0_arr, bounds=(np.array(lo, float), np.array(hi, float)),
                        max_nfev=max_nfev or 200 * (n_vars + 1))
    struct = build_structure(res.x)
    if return_diag:
        max_resid = float(np.max(np.abs(res.fun))) if res.fun.size else 0.0
        return struct, res.nfev, max_resid, bool(res.success)
    return (struct, res.nfev) if return_nfev else struct
