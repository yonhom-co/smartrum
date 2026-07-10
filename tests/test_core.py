"""领域内核补强测试（阶段 6.1）：补 test_kernel 未覆盖的三条性质。

- SNIP 本底「不吞峰」：峰区本底远低于峰高，净谱保留峰形。
- 元素归属自洽性（Kα/Kβ）：合成 Fe 双峰，Kβ/Kα 比合理时自洽通过。
- LOD 公式：LOD = 3√B · (conc/net_counts)，口径 peak_channel / fwhm_window。
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import xraylib

from smartrum.config import get_settings
from smartrum.core.baseline import estimate_baseline
from smartrum.core.elements import assign_elements, line_energy, line_probability, symbol_to_z
from smartrum.core.peaks import detect_peaks
from smartrum.core.qc import compute_qc
from smartrum.io.tabular import load_tabular
from smartrum.models import (
    ConcentrationForm,
    Confidence,
    DetectorType,
    ElementAssignment,
    LodBasis,
    Peak,
    QuantResult,
    QuantTier,
    Spectrum,
)


@pytest.fixture(scope="module")
def real():
    sp = load_tabular(get_settings().samples_dir / "XRF光谱数据.xlsx")
    base = estimate_baseline(sp.counts_np)
    peaks = detect_peaks(sp.energy_np, sp.counts_np, base)
    return sp, base, peaks


# --------------------------------------------------------------------------- #
# SNIP 不吞峰（峰区本底不削峰）
# --------------------------------------------------------------------------- #
def test_baseline_does_not_eat_peaks(real):
    """峰中心处本底应远低于原始计数（净谱保留峰高）。"""
    sp, base, peaks = real
    counts = sp.counts_np
    for pk in peaks[:6]:  # 前 6 个强峰
        i = pk.index
        # 本底不应吃掉峰：baseline < 0.5 * counts（净峰高 > 一半）
        assert base[i] < 0.5 * counts[i], (
            f"峰 {pk.center_kev:.2f} keV 被本底吞噬：base={base[i]:.0f} counts={counts[i]:.0f}"
        )
    # 最强峰净高仍显著
    pk = max(peaks, key=lambda p: p.height)
    assert (counts[pk.index] - base[pk.index]) > 0.3 * counts[pk.index]


# --------------------------------------------------------------------------- #
# Kα/Kβ 自洽性（合成 Fe 双峰）
# --------------------------------------------------------------------------- #
def test_ka_kb_consistency_synthetic_fe():
    """合成 Fe Kα(6.404) + Kβ(7.058) 双峰，强度比 ~0.15 → 自洽通过、均归属 Fe。"""
    ka_kev = line_energy(symbol_to_z("Fe"), xraylib.KA1_LINE)  # 6.404
    kb_kev = line_energy(symbol_to_z("Fe"), xraylib.KB1_LINE)  # ~7.058
    peaks = [
        Peak(index=640, center_kev=ka_kev, height=1000.0, fwhm_kev=0.15,
             area=150.0, net_counts=10000.0, snr=30.0, local_noise_std=3.0),
        Peak(index=706, center_kev=kb_kev, height=150.0, fwhm_kev=0.15,
             area=22.0, net_counts=1500.0, snr=15.0, local_noise_std=3.0),
    ]
    asgn, arts, off = assign_elements(peaks)
    fe_asgn = [a for a in asgn if a.element == "Fe"]
    assert len(fe_asgn) >= 1, "应归属出 Fe"
    ka = next(a for a in fe_asgn if a.line.startswith("Ka"))
    assert ka.consistency_ok, f"Kα/Kβ 自洽应通过：{ka.note}"
    assert "Kb1" in ka.note, f"note 应提及 Kb1 伴线：{ka.note}"


def test_ka_kb_inconsistent_ratio_flagged():
    """Kβ/Kα 比例严重偏离（给 0.9）→ 自洽判 False。"""
    ka_kev = line_energy(symbol_to_z("Fe"), xraylib.KA1_LINE)
    kb_kev = line_energy(symbol_to_z("Fe"), xraylib.KB1_LINE)
    peaks = [
        Peak(index=640, center_kev=ka_kev, height=1000.0, fwhm_kev=0.15,
             area=150.0, net_counts=10000.0, snr=30.0, local_noise_std=3.0),
        Peak(index=706, center_kev=kb_kev, height=900.0, fwhm_kev=0.15,  # 异常高
             area=135.0, net_counts=9000.0, snr=25.0, local_noise_std=3.0),
    ]
    asgn, arts, off = assign_elements(peaks)
    ka = next(a for a in asgn if a.element == "Fe" and a.line.startswith("Ka"))
    assert not ka.consistency_ok, f"比例异常应判不自洽：{ka.note}"
    assert "比例偏离" in ka.note


# --------------------------------------------------------------------------- #
# LOD 公式：LOD = 3√B · (conc / net_counts)
# --------------------------------------------------------------------------- #
def test_lod_formula_peak_channel():
    """U#2：peak_channel 口径下 LOD_count=3√B，浓度 = LOD_count·(conc/net)。"""
    energy = [round(0.01 * i, 3) for i in range(2000)]
    n = len(energy)
    counts = [0.0] * n
    baseline = [0.0] * n
    pk_idx = 640  # 6.40 keV
    baseline[pk_idx] = 10000.0  # B
    counts[pk_idx] = 110000.0
    sp = Spectrum(sample_id="lod", energy_kev=energy, counts=counts)
    peaks = [Peak(index=pk_idx, center_kev=6.40, height=100000.0, fwhm_kev=0.15,
                  area=1500.0, net_counts=100000.0, snr=30.0, local_noise_std=3.0)]
    asgn = [ElementAssignment(peak_idx=pk_idx, element="Fe", line="Ka1",
                             theoretical_kev=6.404, confidence=Confidence.CONFIRMED)]
    quant = [QuantResult(element="Fe", concentration=50.0, form=ConcentrationForm.WT_PCT,
                        tier=QuantTier.TIER_A, net_counts=100000.0, sensitivity=1.0,
                        detected=True)]

    qc = compute_qc(sp, np.asarray(baseline, float), peaks, asgn, quant,
                    detector=DetectorType.SDD, lod_basis=LodBasis.PEAK_CHANNEL,
                    form=ConcentrationForm.WT_PCT)
    fe = next(e for e in qc.elements if e.element == "Fe")
    # B=10000 → 3√B = 300；conc/net = 50/100000 = 5e-4 → LOD = 0.15
    expected = 3.0 * math.sqrt(10000.0) * (50.0 / 100000.0)
    assert abs(fe.lod - expected) < 1e-3, f"LOD 公式不符：{fe.lod} vs {expected}"
    assert fe.lod_basis == LodBasis.PEAK_CHANNEL


def test_lod_formula_fwhm_window():
    """fwhm_window 口径：B = 峰±FWHM 窗内本底积分。"""
    energy = [round(0.01 * i, 3) for i in range(2000)]
    n = len(energy)
    counts = [0.0] * n
    baseline = [0.0] * n
    pk_idx = 640
    for i in range(625, 656):  # 6.40 ± 0.15 → idx 625..655
        baseline[i] = 1000.0
    counts[pk_idx] = 110000.0
    sp = Spectrum(sample_id="lod2", energy_kev=energy, counts=counts)
    peaks = [Peak(index=pk_idx, center_kev=6.40, height=100000.0, fwhm_kev=0.15,
                  area=1500.0, net_counts=100000.0, snr=30.0, local_noise_std=3.0)]
    asgn = [ElementAssignment(peak_idx=pk_idx, element="Fe", line="Ka1",
                             theoretical_kev=6.404, confidence=Confidence.CONFIRMED)]
    quant = [QuantResult(element="Fe", concentration=50.0, form=ConcentrationForm.WT_PCT,
                        tier=QuantTier.TIER_A, net_counts=100000.0, sensitivity=1.0,
                        detected=True)]
    qc = compute_qc(sp, np.asarray(baseline, float), peaks, asgn, quant,
                    detector=DetectorType.SDD, lod_basis=LodBasis.FWHM_WINDOW,
                    form=ConcentrationForm.WT_PCT)
    fe = next(e for e in qc.elements if e.element == "Fe")
    B_window = sum(max(baseline[i], 0) for i in range(625, 656))
    expected = 3.0 * math.sqrt(B_window) * (50.0 / 100000.0)
    assert abs(fe.lod - expected) < 1e-3, f"fwhm_window LOD：{fe.lod} vs {expected}"
    assert fe.lod_basis == LodBasis.FWHM_WINDOW


# --------------------------------------------------------------------------- #
# K/L 歧义区归属（Au L->Ge/Bi/Pt、稀土 L->Ti/V/Cr 误归修复）
# --------------------------------------------------------------------------- #
def test_au_l_cluster_preferred_over_ge_k():
    """Au L 线簇(La1/Lb1/Lg1 按理论比例)在 K/L 歧义区应归 Au，不归邻近的 Ge K。

    待判峰 9.80 keV 同时落在 Ge Kα(9.886)与 Au Lα1(9.713)容差内（K 能量甚至
    略近），但 Au 的 L 多线指纹成立 -> 偏向 Au。
    """
    z = symbol_to_z("Au")
    la1_e = line_energy(z, xraylib.LA1_LINE)
    lb1_e = line_energy(z, xraylib.LB1_LINE)
    lg1_e = line_energy(z, xraylib.LG1_LINE)
    la1_p = line_probability(z, xraylib.LA1_LINE)
    h = 1000.0
    peaks = [
        Peak(index=0, center_kev=9.80, height=h, fwhm_kev=0.30,
             area=150.0, net_counts=10000.0, snr=30.0, local_noise_std=3.0),
        Peak(index=1, center_kev=lb1_e, height=h * line_probability(z, xraylib.LB1_LINE) / la1_p,
             fwhm_kev=0.30, area=100.0, net_counts=7000.0, snr=25.0, local_noise_std=3.0),
        Peak(index=2, center_kev=lg1_e, height=h * line_probability(z, xraylib.LG1_LINE) / la1_p,
             fwhm_kev=0.30, area=30.0, net_counts=1400.0, snr=15.0, local_noise_std=3.0),
    ]
    asgn, _, _ = assign_elements(peaks, tol_kev=0.15, calibrate_offset=False)
    pk0 = next(a for a in asgn if a.peak_idx == 0)
    assert pk0.element == "Au", f"9.80 峰应归 Au(L 线簇)不归 Ge K：{pk0.element} {pk0.note}"


def test_ree_l_preferred_over_transition_k():
    """La L 线(La1+Lb1 按比例)在 K/L 歧义区应归 La，不归邻近的 Ti K。

    La Lα1(4.651)同时落在 Ti Kα(4.511)容差内，但 La 的 L 多线指纹成立 -> 偏向 La。
    """
    z = symbol_to_z("La")
    la1_e = line_energy(z, xraylib.LA1_LINE)
    lb1_e = line_energy(z, xraylib.LB1_LINE)
    lg1_e = line_energy(z, xraylib.LG1_LINE)
    la1_p = line_probability(z, xraylib.LA1_LINE)
    h = 1000.0
    peaks = [
        Peak(index=0, center_kev=la1_e, height=h, fwhm_kev=0.30,
             area=150.0, net_counts=10000.0, snr=30.0, local_noise_std=3.0),
        Peak(index=1, center_kev=lb1_e, height=h * line_probability(z, xraylib.LB1_LINE) / la1_p,
             fwhm_kev=0.30, area=80.0, net_counts=3780.0, snr=25.0, local_noise_std=3.0),
        Peak(index=2, center_kev=lg1_e, height=h * line_probability(z, xraylib.LG1_LINE) / la1_p,
             fwhm_kev=0.30, area=20.0, net_counts=800.0, snr=12.0, local_noise_std=3.0),
    ]
    asgn, _, _ = assign_elements(peaks, tol_kev=0.15, calibrate_offset=False)
    pk0 = next(a for a in asgn if a.peak_idx == 0)
    assert pk0.element == "La", f"{la1_e} 峰应归 La 不归 Ti K：{pk0.element} {pk0.note}"


def test_pure_k_unchanged_no_l_fingerprint():
    """孤立 Fe K 线(无 L 线簇)仍归 Fe：L 指纹不成立时不误判为 L 元素。"""
    ka = line_energy(symbol_to_z("Fe"), xraylib.KA1_LINE)
    kb = line_energy(symbol_to_z("Fe"), xraylib.KB1_LINE)
    peaks = [
        Peak(index=0, center_kev=ka, height=1000.0, fwhm_kev=0.15,
             area=150.0, net_counts=10000.0, snr=30.0, local_noise_std=3.0),
        Peak(index=1, center_kev=kb, height=150.0, fwhm_kev=0.15,
             area=22.0, net_counts=1500.0, snr=15.0, local_noise_std=3.0),
    ]
    asgn, _, _ = assign_elements(peaks)
    fe = [a for a in asgn if a.element == "Fe"]
    assert fe, f"应归属出 Fe：{[(a.element, a.line) for a in asgn]}"
    assert not any(a.element in ("Ho", "Er", "Tm", "Yb") for a in asgn), \
        "纯 Fe 不应被误判为邻近稀土 L 线"


def test_pure_k_sample_ca_fe_zn_unchanged():
    """Ca/Fe/Zn 纯 K 样本归属不变（回归锚点：K/L 修复不破坏纯 K 主元素）。"""
    ca = line_energy(symbol_to_z("Ca"), xraylib.KA1_LINE)
    fe = line_energy(symbol_to_z("Fe"), xraylib.KA1_LINE)
    zn = line_energy(symbol_to_z("Zn"), xraylib.KA1_LINE)
    peaks = [
        Peak(index=0, center_kev=ca, height=500.0, fwhm_kev=0.15,
             area=75.0, net_counts=5000.0, snr=25.0, local_noise_std=2.0),
        Peak(index=1, center_kev=fe, height=300.0, fwhm_kev=0.15,
             area=45.0, net_counts=3000.0, snr=20.0, local_noise_std=2.0),
        Peak(index=2, center_kev=zn, height=120.0, fwhm_kev=0.15,
             area=18.0, net_counts=1200.0, snr=12.0, local_noise_std=2.0),
    ]
    asgn, _, _ = assign_elements(peaks)
    els = {a.element for a in asgn if a.element}
    assert els == {"Ca", "Fe", "Zn"}, f"纯 K 样本归属应变 Ca/Fe/Zn：{els}"
