"""领域内核回归测试：用真实样本校验基线/寻峰/归属/定量的关键性质。"""

from __future__ import annotations

import numpy as np
import pytest

from smartrum.config import get_settings
from smartrum.core.baseline import estimate_baseline, net_spectrum
from smartrum.core.elements import assign_elements, line_energy, symbol_to_z
from smartrum.core.peaks import detect_peaks
from smartrum.core.qc import compute_qc
from smartrum.core.quant import quantify
from smartrum.io.tabular import load_tabular
from smartrum.models import (
    ConcentrationForm,
    DetectorType,
    LodBasis,
)
import xraylib


@pytest.fixture(scope="module")
def spectrum():
    return load_tabular(get_settings().samples_dir / "XRF光谱数据.xlsx")


@pytest.fixture(scope="module")
def baseline(spectrum):
    return estimate_baseline(spectrum.counts_np)


@pytest.fixture(scope="module")
def peaks(spectrum, baseline):
    return detect_peaks(spectrum.energy_np, spectrum.counts_np, baseline)


# ---- 2.2 表格解析 ----
def test_tabular_loads_real_sample(spectrum):
    assert 4000 <= spectrum.n_channels <= 4100, f"应有~4096 通道，实际 {spectrum.n_channels}"
    e = spectrum.energy_np
    assert np.all(np.diff(e) >= 0), "能量轴应升序"
    peak_kev = e[np.argmax(spectrum.counts_np)]
    # 最强峰应在 Ca Kα (~3.7) 或 Fe Kα (~6.5) 附近
    assert abs(peak_kev - 3.7) < 0.3 or abs(peak_kev - 6.5) < 0.3, (
        f"最强峰应在 Ca/Fe Kα 附近，实际 {peak_kev:.3f} keV"
    )


# ---- 2.4 元素谱线 ----
def test_xraylib_line_energies():
    assert abs(line_energy(symbol_to_z("Fe"), xraylib.KA1_LINE) - 6.4039) < 0.001
    assert abs(line_energy(symbol_to_z("Ca"), xraylib.KA1_LINE) - 3.6917) < 0.001


# ---- 2.5 SNIP 本底 ----
def test_baseline_properties(spectrum, baseline):
    assert baseline.shape == spectrum.counts_np.shape
    assert np.all(baseline >= 0)
    assert np.all(baseline <= spectrum.counts_np + 1e-9), "本底 ≤ 原始"
    net = net_spectrum(spectrum.counts_np, baseline)
    assert np.all(net >= 0), "净谱非负"


def test_baseline_tracks_continuum(spectrum, baseline):
    """高能无峰区本底应贴近原始（非被削到 0）—— U#7 修正的回归点。"""
    e = spectrum.energy_np
    hi = e >= 18
    ratio = float(np.median(baseline[hi] / np.clip(spectrum.counts_np[hi], 1, None)))
    assert ratio > 0.5, f"高能区本底应贴合连续谱，ratio={ratio:.3f}"


# ---- 2.6 峰识别 ----
def test_peaks_deterministic(spectrum, baseline):
    p1 = detect_peaks(spectrum.energy_np, spectrum.counts_np, baseline)
    p2 = detect_peaks(spectrum.energy_np, spectrum.counts_np, baseline)
    assert p1 == p2, "峰识别必须确定性"


def test_peaks_find_main_elements(peaks):
    centers = [p.center_kev for p in peaks]
    # Ca ~3.7, Fe ~6.5 应在峰列表中
    assert any(abs(c - 3.7) < 0.3 for c in centers), "缺 Ca 峰"
    assert any(abs(c - 6.5) < 0.3 for c in centers), "缺 Fe 峰"


# ---- 2.7 元素归属 ----
def test_assignment_finds_fe_and_ca(peaks):
    asgn, arts, off = assign_elements(peaks)
    elements = {a.element for a in asgn if a.element}
    assert "Fe" in elements
    assert "Ca" in elements


def test_artifact_stripping_conservative(peaks):
    """假峰剔除不应误剔主峰（保守策略）：Fe(~6.4)/Ca(~3.7) 不该出现在 artifacts。"""
    asgn, arts, off = assign_elements(peaks)
    artifact_centers = [p.center_kev for p in arts]
    assert not any(abs(c - 6.4) < 0.3 for c in artifact_centers), "Fe 主峰被误剔"
    assert not any(abs(c - 3.7) < 0.3 for c in artifact_centers), "Ca 主峰被误剔"


# ---- 2.8 定量 ----
def test_quant_tier_a_normalizes_to_100(peaks):
    asgn, arts, off = assign_elements(peaks)
    qr = quantify(asgn, peaks, detector=DetectorType.SDD, form=ConcentrationForm.WT_PCT)
    assert qr, "定量结果非空"
    total = sum(q.concentration for q in qr)
    assert abs(total - 100.0) < 5.0, f"Tier A 归一应≈100%，实际 {total:.2f}"


def test_quant_oxide_form(peaks):
    asgn, arts, off = assign_elements(peaks)
    qr_ox = quantify(asgn, peaks, detector=DetectorType.SDD, form=ConcentrationForm.OXIDE_WT_PCT)
    # Ca 应转为 CaO（Ca 25 → ~35）
    ca_ox = next((q for q in qr_ox if q.element == "Ca"), None)
    assert ca_ox and ca_ox.concentration > 30, "氧化物形态 Ca 应约为 CaO 值"


# ---- 2.9 质控 ----
def test_qc_lod_and_confidence(peaks, spectrum, baseline):
    asgn, arts, off = assign_elements(peaks)
    qr = quantify(asgn, peaks, detector=DetectorType.SDD, form=ConcentrationForm.WT_PCT)
    qc = compute_qc(
        spectrum, baseline, peaks, asgn, qr,
        detector=DetectorType.SDD, lod_basis=LodBasis.PEAK_CHANNEL,
        form=ConcentrationForm.WT_PCT,
    )
    assert 0.0 <= qc.overall_confidence <= 1.0
    assert qc.elements
    # 每个元素都有 LOD
    for el in qc.elements:
        assert el.lod >= 0
        assert 0.0 <= el.confidence <= 1.0
