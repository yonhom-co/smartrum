"""定量计算（U#4 单位形态 / U#7 探测器效率）。

分级：
- Tier A（默认，无标样）：基于净峰强度的半定量。
  w_i ∝ net_counts_i / S_i，S_i = line_prob × fluor_yield × detector_eff(E) × (1/吸收修正)
  无标样时不做基体吸收修正（设为 1），报告明确标注「半定量（无标样）」。
- Tier B（有标样）：线性校准 w = a*I + b，接口预留 calibration 对象。
- Tier C（基本参数法 FP）：远期，仅留接口。

单位形态转换（U#4）：默认 wt%，支持 at% / ppm / oxide_wt%。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

import xraylib

from smartrum.core.elements import (
    fluorescent_yield,
    line_energy,
    line_probability,
    symbol_to_z,
)
from smartrum.core.elements_eff import detector_efficiency
from smartrum.models import (
    ConcentrationForm,
    Confidence,
    DetectorType,
    ElementAssignment,
    Peak,
    QuantResult,
    QuantTier,
)

# 常见金属氧化物分子量（金属:氧化物分子量比）
_OXIDE_RATIO = {
    "Na": 61.98 / (2 * 22.99),  # Na2O
    "Mg": 40.30 / 24.30,  # MgO
    "Al": 101.96 / (2 * 26.98),  # Al2O3
    "Si": 60.08 / 28.09,  # SiO2
    "P": 141.94 / (2 * 30.97),  # P2O5
    "S": 80.06 / 32.07,  # SO3
    "K": 94.20 / (2 * 39.10),  # K2O
    "Ca": 56.08 / 40.08,  # CaO
    "Ti": 79.87 / 47.87,  # TiO2
    "V": 181.88 / (2 * 50.94),  # V2O5
    "Cr": 151.99 / (2 * 52.00),  # Cr2O3
    "Mn": 70.94 / 54.94,  # MnO  (常见，另有 Mn2O3/MnO2)
    "Fe": 159.69 / (2 * 55.85),  # Fe2O3
    "Co": 74.93 / 58.93,  # CoO
    "Ni": 74.69 / 58.69,  # NiO
    "Cu": 79.55 / 63.55,  # CuO
    "Zn": 81.38 / 65.38,  # ZnO
    "As": 197.84 / (2 * 74.92),  # As2O5
    "Pb": 223.20 / 207.2,  # PbO
}


@dataclass
class Calibration:
    """Tier B 标样校准：element -> (slope a, intercept b)。"""

    coeffs: dict[str, tuple[float, float]] = field(default_factory=dict)


def _element_main_line(assignment: ElementAssignment) -> str:
    """归属的谱线；优先 Kα/Kβ，已由 assign 给出。"""
    return assignment.line or "Ka1"


def _line_macro_by_name(name: str):
    mapping = {
        "Ka1": xraylib.KA1_LINE, "Ka2": xraylib.KA2_LINE,
        "Kb1": xraylib.KB1_LINE, "Kb2": xraylib.KB2_LINE,
        "La1": xraylib.LA1_LINE, "La2": xraylib.LA2_LINE,
        "Lb1": xraylib.LB1_LINE, "Lb2": xraylib.LB2_LINE,
        "Lg1": xraylib.LG1_LINE,
    }
    return mapping.get(name, xraylib.KA1_LINE)


def sensitivity(
    element: str,
    line: str,
    detector: DetectorType = DetectorType.SDD,
) -> float:
    """相对灵敏度 S_i = line_prob × fluor_yield × detector_eff(E)。

    用于 Tier A 半定量。单位无关（相对值，最终归一化）。
    """
    z = symbol_to_z(element)
    macro = _line_macro_by_name(line)
    series_shell = xraylib.K_SHELL if line.startswith("K") else xraylib.L3_SHELL
    try:
        prob = line_probability(z, macro)
    except Exception:
        prob = 1.0
    try:
        yield_ = fluorescent_yield(z, series_shell)
    except Exception:
        yield_ = 0.5
    E = line_energy(z, macro)
    eff = detector_efficiency(E, detector)
    return prob * yield_ * eff


def quantify_tier_a(
    assignments: list[ElementAssignment],
    peaks: list[Peak],
    detector: DetectorType = DetectorType.SDD,
    form: ConcentrationForm = ConcentrationForm.WT_PCT,
    intensity_unreliable: bool = False,
) -> list[QuantResult]:
    """Tier A 无标样半定量。

    步骤：
    1. 每元素取其主峰（Kα 优先 → 最高净计数）的 net_counts。
    2. w_i ∝ net_counts_i / S_i，归一化到 100%（仅含被检出元素）。
    3. 单位形态转换。

    Args:
        intensity_unreliable: 图像来源强度不可靠时降级（U#6），标记 note。
    """
    pkmap = {p.index: p for p in peaks}

    # 元素 -> (best net_counts, line, sensitivity)
    by_elem: dict[str, dict] = defaultdict(lambda: {"net": -1.0, "line": "", "S": 0.0, "peak_idx": -1})
    for a in assignments:
        if not a.element or a.confidence == Confidence.ARTIFACT:
            continue
        pk = pkmap.get(a.peak_idx)
        if pk is None or pk.net_counts <= 0:
            continue
        # 主线优先：Kα > Ka2 > Kb；同线取更大净计数
        cur = by_elem[a.element]
        rank = _line_rank(a.line)
        better = (rank, pk.net_counts) > (cur["rank"], cur["net"]) if "rank" in cur else True
        if "rank" not in cur or better:
            cur.update(
                rank=rank, net=pk.net_counts, line=a.line,
                S=sensitivity(a.element, a.line, detector), peak_idx=a.peak_idx,
            )

    results: list[QuantResult] = []
    raw: dict[str, float] = {}
    Ss: dict[str, float] = {}
    nets: dict[str, float] = {}
    lines: dict[str, str] = {}
    for elem, info in by_elem.items():
        if info["net"] <= 0 or info["S"] <= 0:
            continue
        w = info["net"] / info["S"]
        raw[elem] = w
        Ss[elem] = info["S"]
        nets[elem] = info["net"]
        lines[elem] = info["line"]

    total = sum(raw.values())
    if total <= 0:
        return []

    note = "半定量(无标样)。" + ("强度来源不可靠(图像数字化)。" if intensity_unreliable else "")

    for elem, w in raw.items():
        wt_pct = w / total * 100.0
        conc, use_form = _convert(wt_pct, elem, form)
        results.append(
            QuantResult(
                element=elem,
                concentration=round(conc, 4),
                form=use_form,
                tier=QuantTier.TIER_A,
                net_counts=round(nets[elem], 4),
                sensitivity=round(Ss[elem], 6),
                detected=True,
                note=note,
            )
        )

    results.sort(key=lambda r: -r.concentration)
    return results


def _line_rank(line: str) -> int:
    """主线优先级：Kα1(0) > Kα2(1) > Kβ1(2) > Kβ2(3) > Lα1(4)..."""
    order = ["Ka1", "Ka2", "Kb1", "Kb2", "La1", "La2", "Lb1", "Lb2", "Lg1"]
    return order.index(line) if line in order else 99


def _convert(wt_pct: float, element: str, form: ConcentrationForm) -> tuple[float, ConcentrationForm]:
    """wt% → 目标形态。wt% 是内部归一基准。"""
    if form == ConcentrationForm.WT_PCT:
        return wt_pct, ConcentrationForm.WT_PCT
    if form == ConcentrationForm.PPM:
        return wt_pct * 1e4, ConcentrationForm.PPM
    if form == ConcentrationForm.AT_PCT:
        try:
            aw = float(xraylib.AtomicWeight(symbol_to_z(element)))
        except Exception:
            aw = 50.0
        return wt_pct / aw, ConcentrationForm.AT_PCT
    if form == ConcentrationForm.OXIDE_WT_PCT:
        ratio = _OXIDE_RATIO.get(element)
        if ratio is None:
            return wt_pct, ConcentrationForm.WT_PCT  # 无氧化物形态则回退 wt%
        return wt_pct * ratio, ConcentrationForm.OXIDE_WT_PCT
    return wt_pct, ConcentrationForm.WT_PCT


def quantify(
    assignments: list[ElementAssignment],
    peaks: list[Peak],
    detector: DetectorType = DetectorType.SDD,
    form: ConcentrationForm = ConcentrationForm.WT_PCT,
    calibration: Optional[Calibration] = None,
    intensity_unreliable: bool = False,
) -> list[QuantResult]:
    """定量总入口：有标样走 Tier B，否则 Tier A。"""
    if calibration and calibration.coeffs:
        return _quantify_tier_b(assignments, peaks, calibration, detector, form)
    return quantify_tier_a(assignments, peaks, detector, form, intensity_unreliable)


def _quantify_tier_b(
    assignments: list[ElementAssignment],
    peaks: list[Peak],
    cal: Calibration,
    detector: DetectorType,
    form: ConcentrationForm,
) -> list[QuantResult]:
    pkmap = {p.index: p for p in peaks}
    results: list[QuantResult] = []
    for elem, (a, b) in cal.coeffs.items():
        # 找该元素主峰净计数
        net = 0.0
        for asg in assignments:
            if asg.element == elem and asg.confidence != Confidence.ARTIFACT:
                pk = pkmap.get(asg.peak_idx)
                if pk and pk.net_counts > net:
                    net = pk.net_counts
        if net <= 0:
            results.append(QuantResult(
                element=elem, concentration=0.0, form=form, tier=QuantTier.TIER_B,
                detected=False, note="<LOD 或未检出"
            ))
            continue
        conc, use_form = _convert(a * net + b, elem, form)
        results.append(QuantResult(
            element=elem, concentration=round(conc, 4), form=use_form,
            tier=QuantTier.TIER_B, net_counts=round(net, 4),
            sensitivity=round(a, 6), detected=conc > 0,
            note="有标样校准",
        ))
    results.sort(key=lambda r: -r.concentration)
    return results


__all__ = ["Calibration", "quantify", "quantify_tier_a", "sensitivity"]
