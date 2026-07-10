"""FP 正向建模物理正确性测试（阶段 7 第一步）。

不接 DAG，仅验证 forward_model 的物理合理性：线能、Kβ/Kα 比、基体吸收、激发阈值。
"""

from __future__ import annotations

import xraylib
import pytest

from smartrum.core.fp import forward_model
from smartrum.models import InstrumentParams, Layer, Structure

# Sherman 积分在吸收边处不连续，quad 偶发良性 IntegrationWarning，忽略
pytestmark = pytest.mark.filterwarnings("ignore::scipy.integrate.IntegrationWarning")


def _fe_cr_ni():
    return Structure(layers=[Layer(composition={"Fe": 0.7, "Cr": 0.2, "Ni": 0.1})])


def test_forward_model_line_energy_and_positivity():
    """线能正确、所有激发线强度 > 0、Fe Kα > Fe Kβ、Fe(70%) 最强。"""
    inst = InstrumentParams(tube_kv=30.0)
    lines = [(26, xraylib.KA1_LINE), (26, xraylib.KB1_LINE),
             (24, xraylib.KA1_LINE), (28, xraylib.KA1_LINE)]
    out = forward_model(_fe_cr_ni(), inst, lines)

    assert abs(xraylib.LineEnergy(26, xraylib.KA1_LINE) - 6.404) < 0.01
    assert all(v > 0 for v in out.values()), out
    assert out[(26, xraylib.KA1_LINE)] > out[(26, xraylib.KB1_LINE)]  # Kα 主峰
    assert out[(26, xraylib.KA1_LINE)] > out[(24, xraylib.KA1_LINE)]  # Fe 占 70%
    assert out[(26, xraylib.KA1_LINE)] > out[(28, xraylib.KA1_LINE)]


def test_forward_model_kb_ka_ratio_physical():
    """Fe Kβ/Kα 强度比应落在物理区间（理论 RadRate 比≈0.13；含吸收后偏移）。"""
    struct = Structure(layers=[Layer(composition={"Fe": 1.0})])
    inst = InstrumentParams(tube_kv=30.0)
    out = forward_model(struct, inst,
                        [(26, xraylib.KA1_LINE), (26, xraylib.KB1_LINE)])
    ratio = out[(26, xraylib.KB1_LINE)] / out[(26, xraylib.KA1_LINE)]
    assert 0.05 < ratio < 0.25, f"Kβ/Kα 比 {ratio} 超出物理区间"


def test_forward_model_heavy_matrix_absorption():
    """重基体（Pb）强吸收 Fe Kα：单位质量分数的 Fe Kα 强度应低于纯 Fe。"""
    inst = InstrumentParams(tube_kv=30.0)
    line = (26, xraylib.KA1_LINE)
    pure = forward_model(Structure(layers=[Layer(composition={"Fe": 1.0})]),
                         inst, [line])[(26, xraylib.KA1_LINE)]
    mixed = forward_model(Structure(layers=[Layer(composition={"Fe": 0.5, "Pb": 0.5})]),
                          inst, [line])[(26, xraylib.KA1_LINE)]
    # 单位质量分数强度：Pb 基体下应更低（吸收增强）
    assert mixed / 0.5 < pure / 1.0, "Pb 基体应降低 Fe Kα 单位质量分数强度"


def test_forward_model_no_excitation_below_edge():
    """管压低于吸收边时强度为 0（无法激发）。"""
    struct = Structure(layers=[Layer(composition={"Fe": 1.0})])
    inst = InstrumentParams(tube_kv=5.0)  # < Fe K 边 7.112 keV
    out = forward_model(struct, inst, [(26, xraylib.KA1_LINE)])
    assert out[(26, xraylib.KA1_LINE)] == 0.0


def test_forward_model_intensity_scales_with_concentration():
    """纯元素下，浓度（质量分数）放大 → 强度放大（近似线性，bulk 自吸收略偏）。"""
    inst = InstrumentParams(tube_kv=30.0)
    line = (26, xraylib.KA1_LINE)
    i1 = forward_model(Structure(layers=[Layer(composition={"Fe": 0.1, "Cu": 0.9})]),
                       inst, [line])[(26, xraylib.KA1_LINE)]
    i2 = forward_model(Structure(layers=[Layer(composition={"Fe": 0.2, "Cu": 0.8})]),
                       inst, [line])[(26, xraylib.KA1_LINE)]
    assert i2 > i1  # Fe 翻倍，强度上升


# --------------------------------------------------------------------------- #
# 反演（invert）：合成已知结构 → forward → invert → 浓度回收
# --------------------------------------------------------------------------- #
def test_invert_recovers_composition():
    """合成已知结构 → forward → invert → 浓度回收（主量 ±2%）。"""
    from smartrum.core.fp import invert

    known = {"Fe": 0.7, "Cr": 0.2, "Ni": 0.1}
    inst = InstrumentParams(tube_kv=30.0)
    lines = [(26, xraylib.KA1_LINE), (24, xraylib.KA1_LINE), (28, xraylib.KA1_LINE)]
    measured = forward_model(Structure(layers=[Layer(composition=known)]), inst, lines)
    rec = invert(measured, [26, 24, 28], inst)
    comp = rec.layers[0].composition
    assert abs(comp["Fe"] - 0.7) < 0.02, comp
    assert abs(comp["Cr"] - 0.2) < 0.02, comp
    assert abs(comp["Ni"] - 0.1) < 0.02, comp


def test_invert_robust_to_noise():
    """forward + 5% 噪声 → invert → 主量回收 ±5%。"""
    import numpy as np
    from smartrum.core.fp import invert

    known = {"Fe": 0.6, "Cr": 0.25, "Ni": 0.15}
    inst = InstrumentParams(tube_kv=30.0)
    lines = [(26, xraylib.KA1_LINE), (24, xraylib.KA1_LINE), (28, xraylib.KA1_LINE)]
    measured = forward_model(Structure(layers=[Layer(composition=known)]), inst, lines)
    rng = np.random.default_rng(42)
    noisy = {k: max(v * (1 + rng.normal(0, 0.05)), 1e-9) for k, v in measured.items()}
    rec = invert(noisy, [26, 24, 28], inst)
    comp = rec.layers[0].composition
    assert abs(comp["Fe"] - 0.6) < 0.05, comp
    assert abs(comp["Cr"] - 0.25) < 0.05, comp
    assert abs(comp["Ni"] - 0.15) < 0.05, comp


def test_invert_initial_guess_accelerates():
    """LLM 给的近真值初值 → FP 收敛 nfev 不高于等量起点（AI 加速 FP）。"""
    from smartrum.core.fp import invert

    known = {"Fe": 0.7, "Cr": 0.2, "Ni": 0.1}
    inst = InstrumentParams(tube_kv=30.0)
    lines = [(26, xraylib.KA1_LINE), (24, xraylib.KA1_LINE), (28, xraylib.KA1_LINE)]
    measured = forward_model(Structure(layers=[Layer(composition=known)]), inst, lines)
    _, n_equal = invert(measured, [26, 24, 28], inst, return_nfev=True)
    # 近真值初值（LLM 粗估，略偏）
    guess = {"Fe": 0.6, "Cr": 0.25, "Ni": 0.15}
    rec, n_guess = invert(measured, [26, 24, 28], inst,
                          initial_guess=guess, return_nfev=True)
    assert n_guess <= n_equal, f"初值应加速收敛：n_guess={n_guess} > n_equal={n_equal}"
    # 初值不影响最终回收精度
    comp = rec.layers[0].composition
    assert abs(comp["Fe"] - 0.7) < 0.02, comp


# --------------------------------------------------------------------------- #
# 多层 FP（阶段 10）：forward_model_multilayer + invert_multilayer
# 单层等价保回归（FR-006）；双层回收守 SC-001/002。
# --------------------------------------------------------------------------- #
def test_forward_model_multilayer_single_layer_equivalence():
    """多层函数对单层 bulk 等价 forward_model（保回归，FR-006）。"""
    from smartrum.core.fp import forward_model_multilayer

    inst = InstrumentParams(tube_kv=30.0)
    lines = [(26, xraylib.KA1_LINE), (26, xraylib.KB1_LINE), (29, xraylib.KA1_LINE)]
    struct = Structure(layers=[Layer(composition={"Fe": 0.7, "Cr": 0.2, "Ni": 0.1})])
    ml = forward_model_multilayer(struct, inst, lines)
    sl = forward_model(struct, inst, lines)
    for k in lines:
        assert abs(ml[k] - sl[k]) <= 1e-6 * max(sl[k], 1e-12), (k, ml[k], sl[k])


def test_invert_multilayer_double_layer_recovers():
    """合成双层（Cu 1μm 镀层 + Fe 基底）-> 多层反演 -> 厚度 ±20%、成分 ±0.05（SC-001）。"""
    from smartrum.core.fp import forward_model_multilayer, invert_multilayer

    inst = InstrumentParams(tube_kv=30.0)
    lines = [(29, xraylib.KA1_LINE), (29, xraylib.KB1_LINE),
             (26, xraylib.KA1_LINE), (26, xraylib.KB1_LINE)]
    true_struct = Structure(layers=[
        Layer(composition={"Cu": 1.0}, thickness_um=1.0),
        Layer(composition={"Fe": 1.0}, thickness_um=0.0),
    ])
    measured = forward_model_multilayer(true_struct, inst, lines)
    rec = invert_multilayer(measured, [["Cu"], ["Fe"]], inst)
    top, sub = rec.layers
    assert abs(top.thickness_um - 1.0) / 1.0 <= 0.20, top.thickness_um  # SC-001 厚度 ±20%
    assert top.composition.get("Cu", 0) > 0.95  # 单元素层成分 ≈1
    assert sub.composition.get("Fe", 0) > 0.95
    assert sub.thickness_um == 0.0  # 基底半无限


def test_invert_multilayer_double_layer_noise():
    """双层 +5% 噪声 -> 厚度 ±30%、成分 ±0.08（SC-002）。"""
    import numpy as np
    from smartrum.core.fp import forward_model_multilayer, invert_multilayer

    inst = InstrumentParams(tube_kv=30.0)
    lines = [(29, xraylib.KA1_LINE), (29, xraylib.KB1_LINE),
             (26, xraylib.KA1_LINE), (26, xraylib.KB1_LINE)]
    true_struct = Structure(layers=[
        Layer(composition={"Cu": 1.0}, thickness_um=1.0),
        Layer(composition={"Fe": 1.0}, thickness_um=0.0),
    ])
    measured = forward_model_multilayer(true_struct, inst, lines)
    rng = np.random.default_rng(7)
    noisy = {k: max(v * (1 + rng.normal(0, 0.05)), 1e-9) for k, v in measured.items()}
    rec = invert_multilayer(noisy, [["Cu"], ["Fe"]], inst)
    top, sub = rec.layers
    assert abs(top.thickness_um - 1.0) / 1.0 <= 0.30, top.thickness_um  # SC-002 厚度 ±30%
    assert top.composition.get("Cu", 0) > 0.92
    assert sub.composition.get("Fe", 0) > 0.92


def test_invert_multilayer_au_cu_l_lines():
    """Au|Cu 镀金场景（Au L 线 + Cu K 线 @50kV）多层回收（US1/AC1，L 线路径）。"""
    from smartrum.core.fp import forward_model_multilayer, invert_multilayer

    inst = InstrumentParams(tube_kv=50.0)
    lines = [(79, xraylib.LA1_LINE), (79, xraylib.LB1_LINE),
             (29, xraylib.KA1_LINE), (29, xraylib.KB1_LINE)]
    true_struct = Structure(layers=[
        Layer(composition={"Au": 1.0}, thickness_um=0.5),
        Layer(composition={"Cu": 1.0}, thickness_um=0.0),
    ])
    measured = forward_model_multilayer(true_struct, inst, lines)
    # L 线激发：Au La1 > 0、Cu Ka1 > 0（验证 L 线路径非 0）
    assert measured[(79, xraylib.LA1_LINE)] > 0, "Au La1 应被激发"
    assert measured[(29, xraylib.KA1_LINE)] > 0, "Cu Ka1 应被激发"
    rec = invert_multilayer(measured, [["Au"], ["Cu"]], inst)
    top, sub = rec.layers
    assert abs(top.thickness_um - 0.5) / 0.5 <= 0.25, top.thickness_um  # L 线多层 ±25%
    assert top.composition.get("Au", 0) > 0.95
    assert sub.composition.get("Cu", 0) > 0.95
