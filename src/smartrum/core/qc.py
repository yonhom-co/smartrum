"""质控：检出限 LOD（U#2 口径可配）+ 置信度。

LOD_i = 3 * sqrt(B_i) / S_i
- B_i 取法可配（U#2）：peak_channel（峰中心道本底）/ fwhm_window（峰±FWHM 窗内本底积分）
- S_i 与定量灵敏度同源（含探测器效率 U#7）

置信度：综合 snr + 谱线自洽 + 定量 tier。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from smartrum.models import (
    ConcentrationForm,
    Confidence,
    DetectorType,
    ElementAssignment,
    LodBasis,
    Peak,
    QCElement,
    QCInfo,
    QuantResult,
    QuantTier,
    Spectrum,
)
from smartrum.core.quant import sensitivity, _line_macro_by_name, _convert


@dataclass
class QCConfig:
    lod_basis: LodBasis = LodBasis.PEAK_CHANNEL
    detector: DetectorType = DetectorType.SDD
    confidence_floor: float = 0.05


def compute_qc(
    spectrum: Spectrum,
    baseline: np.ndarray,
    peaks: list[Peak],
    assignments: list[ElementAssignment],
    quant: list[QuantResult],
    detector: DetectorType = DetectorType.SDD,
    lod_basis: LodBasis = LodBasis.PEAK_CHANNEL,
    form: ConcentrationForm = ConcentrationForm.WT_PCT,
) -> QCInfo:
    """计算每元素 LOD 与置信度，组装 QCInfo。"""
    e = spectrum.energy_np
    step = spectrum.channel_step
    b = np.asarray(baseline, float)
    net = np.clip(spectrum.counts_np - b, 0, None)

    pkmap = {p.index: p for p in peaks}
    # 元素 -> 主峰（Kα 优先 / assigned）
    elem_main: dict[str, ElementAssignment] = {}
    for a in assignments:
        if not a.element or a.confidence == Confidence.ARTIFACT:
            continue
        if a.element not in elem_main:
            elem_main[a.element] = a
        else:
            # Kα 优先
            prev = elem_main[a.element]
            if _line_rank(a.line) < _line_rank(prev.line):
                elem_main[a.element] = a

    quant_by_elem = {q.element: q for q in quant}

    elements: list[QCElement] = []
    confidences: list[float] = []
    weights: list[float] = []

    for elem, a in elem_main.items():
        pk = pkmap.get(a.peak_idx)
        if pk is None:
            continue
        S = sensitivity(elem, a.line, detector)
        if S <= 0:
            continue

        # 本底 B（按口径，U#2）
        B = _background_B(pk, b, e, step, lod_basis)
        lod_count = 3.0 * np.sqrt(max(B, 0.0))
        # LOD 浓度：参考 Tier A 归一基准（无标样时用 S 反推 wt%）
        lod_conc = _lod_to_concentration(lod_count, S, quant, elem, form)

        # 置信度
        conf = _confidence(pk, a)
        q = quant_by_elem.get(elem)
        detected = q.detected if q else (pk.net_counts > lod_count)
        # 未检出标记
        note = ""
        if q and q.concentration < lod_conc:
            detected = False
            note = f"<LOD ({lod_conc:.4g} {form.value})"

        # 归一化记录供整体置信度
        confidences.append(conf)
        weights.append(pk.net_counts)

        elements.append(QCElement(
            element=elem,
            lod=round(lod_conc, 6),
            confidence=round(conf, 3),
            detected=detected,
            lod_basis=lod_basis,
            note=note or (a.note if not a.consistency_ok else ""),
        ))

    overall = (
        float(np.average(confidences, weights=weights))
        if confidences and sum(weights) > 0 else 0.0
    )

    return QCInfo(
        elements=elements,
        overall_confidence=round(overall, 3),
        calibration_note=_calib_note(lod_basis, detector, quant),
        detector=detector,
        lod_basis=lod_basis,
    )


def _background_B(
    pk: Peak, baseline: np.ndarray, e: np.ndarray, step: float, basis: LodBasis
) -> float:
    """U#2：LOD 中本底 B 的取法。"""
    i = pk.index
    if basis == LodBasis.PEAK_CHANNEL:
        return float(max(baseline[i], 0.0))
    # FWHM window：峰±FWHM 内本底积分（计数）
    half_kev = pk.fwhm_kev
    lo_e = pk.center_kev - half_kev
    hi_e = pk.center_kev + half_kev
    mask = (e >= lo_e) & (e <= hi_e)
    if not mask.any():
        return float(max(baseline[i], 0.0))
    return float(np.clip(baseline[mask], 0, None).sum())


def _lod_to_concentration(
    lod_count: float,
    S: float,
    quant: list[QuantResult],
    elem: str,
    form: ConcentrationForm,
) -> float:
    """把 LOD（计数级）转成浓度。无标样时按 Tier A 归一基准反推。"""
    q = next((x for x in quant if x.element == elem), None)
    if q and q.net_counts > 0 and q.sensitivity > 0:
        # 用定量结果的浓度/计数比线性外推
        ratio = q.concentration / q.net_counts if q.net_counts > 0 else 0.0
        lod_conc = lod_count * ratio
        # 若定量形态与目标不同需转：这里直接用 q 的形态
        return lod_conc
    # 无定量结果：用与 Tier A 一致的归一（需 total，这里退化用 S 比例）
    return lod_count / S  # 粗略，仅量级


def _confidence(pk: Peak, a: ElementAssignment) -> float:
    """元素置信度 [0,1]：snr + 自洽性。"""
    snr_score = min(1.0, pk.snr / 30.0)
    consist_score = 1.0 if a.consistency_ok else 0.3
    conf = 0.5 * snr_score + 0.5 * consist_score
    if a.confidence == Confidence.TENTATIVE:
        conf *= 0.8
    if a.confidence == Confidence.UNASSIGNED:
        conf *= 0.3
    return float(max(conf, 0.0))


def _line_rank(line: str) -> int:
    order = ["Ka1", "Ka2", "Kb1", "Kb2", "La1", "La2", "Lb1", "Lb2", "Lg1"]
    return order.index(line) if line in order else 99


def _calib_note(
    lod_basis: LodBasis, detector: DetectorType, quant: list[QuantResult]
) -> str:
    tier = quant[0].tier if quant else QuantTier.TIER_A
    return (
        f"定量:{tier.value}; 探测器:{detector.value}; "
        f"LOD口径:B={lod_basis.value}, LOD=3√B/S (灵敏度含探测器效率)"
    )


__all__ = ["QCConfig", "compute_qc"]
