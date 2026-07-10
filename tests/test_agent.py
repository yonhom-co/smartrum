"""Agent 编排层回归测试（阶段 3 出口验收 + U#8/U#9 契约）。

默认全走确定性兜底（无 LLM key），保证测试可离线复现。
不 mock LLM（宪法 v2.0.0 原则 IV）：LLM 决策分支仅由真实 LLM 测试覆盖，
用 SMARTRUM_RUN_LLM_TESTS=1 + 真实 DEEPSEEK_API_KEY 显式开启，默认跳过。
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from smartrum.config import get_settings


# --------------------------------------------------------------------------- #
# 固定件：强制确定性路径（无 LLM key + tmp 输出目录）
# --------------------------------------------------------------------------- #
@pytest.fixture
def det(monkeypatch, tmp_path):
    """强制决策节点走确定性降级：清空 llm_api_key、输出指到 tmp_path。

    节点按名查 get_settings，故同时 patch config 与 agent.state 两处命名空间。
    monkeypatch 测试后自动还原单例属性，不污染其它测试。
    """
    import smartrum.agent.state as st
    import smartrum.config as cfg

    s = get_settings()
    monkeypatch.setattr(s, "llm_api_key", "")
    monkeypatch.setattr(s, "quant_tier", "tier_a")  # 防御：强制 Tier A，免疫前序测试的 tier_c 泄漏
    monkeypatch.setattr(s, "output_dir", tmp_path)
    monkeypatch.setattr(cfg, "get_settings", lambda: s)
    monkeypatch.setattr(st, "get_settings", lambda: s)
    return s


@pytest.fixture
def xlsx_path() -> str:
    return str(get_settings().samples_dir / "XRF光谱数据.xlsx")


@pytest.fixture
def png_path() -> str:
    return str(get_settings().samples_dir / "XRF光谱图.png")


# --------------------------------------------------------------------------- #
# tool_check_consistency 回归
# 曾因访问 state.energy_uncalibrated（实为 state.spectrum.energy_uncalibrated）
# 每次 raise AttributeError → execute_tool 回 {ok:false}，LLM 无法自修正。
# --------------------------------------------------------------------------- #
def _state_with_fe_peaks(uncalibrated: bool = False):
    from smartrum.agent.state import SharedState
    from smartrum.models import DataSource, Peak, Spectrum

    return SharedState(
        sample_id="t",
        spectrum=Spectrum(
            sample_id="t",
            energy_kev=[0.0, 1.0, 2.0],
            counts=[1.0, 1.0, 1.0],
            source=DataSource.TABULAR,
            energy_uncalibrated=uncalibrated,
        ),
        peaks=[
            Peak(index=0, center_kev=6.40, height=1000.0, fwhm_kev=0.15,
                 area=150.0, net_counts=1500.0, snr=100.0, local_noise_std=10.0),
            Peak(index=1, center_kev=7.06, height=135.0, fwhm_kev=0.15,
                 area=20.0, net_counts=200.0, snr=13.0, local_noise_std=10.0),
        ],
        energy_offset=0.0,
    )


def test_tool_check_consistency_fe_ka_kb_passes():
    """Fe Kα+Kβ 比例合理 → consistent=True；回归：不再因 energy_uncalibrated 崩溃。"""
    from smartrum.agent.tools import tool_check_consistency

    out = tool_check_consistency(_state_with_fe_peaks(uncalibrated=False),
                                 peak_kev=6.40, element="Fe", line="Ka1")
    assert out["ok"], out
    assert out["consistent"] is True
    assert out["companion"] == "Kb1"


def test_tool_check_consistency_image_uncalibrated_no_crash():
    """图像来源 energy_uncalibrated=True 走容差放宽分支，不再 AttributeError。"""
    from smartrum.agent.tools import tool_check_consistency

    out = tool_check_consistency(_state_with_fe_peaks(uncalibrated=True),
                                 peak_kev=6.40, element="Fe", line="Ka1")
    assert out["ok"], out


def test_tool_check_consistency_peaks_not_ready():
    """peaks 未就绪时早返回，不触达 spectrum 访问。"""
    from smartrum.agent.state import SharedState
    from smartrum.agent.tools import tool_check_consistency

    out = tool_check_consistency(SharedState(sample_id="t"),
                                 peak_kev=6.40, element="Fe", line="Ka1")
    assert out["ok"] is False
    assert "未就绪" in out["error"]


# --------------------------------------------------------------------------- #
# 其余工具 + 分发层（make_tool_map/execute_tool）回归
# 这层之前零覆盖，tool_check_consistency 的 bug 因此漏网。
# --------------------------------------------------------------------------- #
def test_tool_inspect_spectrum_summary():
    from smartrum.agent.tools import tool_inspect_spectrum

    out = tool_inspect_spectrum(_state_with_fe_peaks())
    assert out["ok"], out
    assert out["source"] == "tabular"
    assert out["energy_uncalibrated"] is False
    assert isinstance(out["top_peaks"], list) and out["top_peaks"]


def test_tool_inspect_spectrum_no_spectrum_errors():
    from smartrum.agent.state import SharedState
    from smartrum.agent.tools import tool_inspect_spectrum

    out = tool_inspect_spectrum(SharedState(sample_id="t"))  # spectrum=None
    assert out["ok"] is False
    assert "spectrum" in out["error"]


def test_tool_query_lines_fe_in_range():
    from smartrum.agent.tools import tool_query_lines

    out = tool_query_lines(_state_with_fe_peaks(), emin=6.3, emax=6.6, series="K")
    assert out["ok"], out
    assert out["count"] > 0
    assert "Fe" in {ln["el"] for ln in out["lines"]}


def test_tool_inspect_image_calibration_tabular():
    from smartrum.agent.tools import tool_inspect_image_calibration

    out = tool_inspect_image_calibration(_state_with_fe_peaks())
    assert out["ok"] and out["needs_calib"] is False


def test_tool_read_state_allowed_keys_all_ok():
    from smartrum.agent.tools import tool_read_state

    st = _state_with_fe_peaks()
    for key in ["energy_offset", "peaks_summary", "assignments_summary",
                "quant_summary", "qc_summary"]:
        out = tool_read_state(st, key)
        assert out["ok"], (key, out)


def test_tool_read_state_disallowed_key_rejected():
    from smartrum.agent.tools import tool_read_state

    out = tool_read_state(_state_with_fe_peaks(), key="spectrum")
    assert out["ok"] is False


def test_tool_write_state_energy_offset_ok():
    from smartrum.agent.tools import tool_write_state

    st = _state_with_fe_peaks()
    out = tool_write_state(st, key="energy_offset", value=0.05)
    assert out["ok"], out
    assert st.energy_offset == 0.05


def test_tool_write_state_non_writable_rejected():
    from smartrum.agent.tools import tool_write_state

    out = tool_write_state(_state_with_fe_peaks(), key="peaks", value=[])
    assert out["ok"] is False


def test_execute_tool_dispatch_unknown_and_exception_soft_fail():
    """分发层：未知工具/异常都软失败回 {ok:false}，不抛（覆盖零覆盖层）。"""
    from smartrum.agent.tools import execute_tool, make_tool_map

    tm = make_tool_map(_state_with_fe_peaks())
    assert set(tm) == {"inspect_spectrum", "query_lines", "check_consistency",
                       "inspect_image_calibration", "read_state", "write_state"}

    # 正常分发
    assert execute_tool(tm, "inspect_spectrum", {})["ok"]

    # 拼错名 → 未知工具
    out = execute_tool(tm, "check_consistancy", {})
    assert out["ok"] is False and "未知工具" in out["error"]

    # 缺必填参 → 异常被兜成 ok:false（不抛出）
    out = execute_tool(tm, "check_consistency", {})
    assert out["ok"] is False and "执行失败" in out["error"]


# --------------------------------------------------------------------------- #
# 契约常量
# --------------------------------------------------------------------------- #
def test_partial_contract_constants():
    """U#8 半成功契约常量齐备。"""
    from smartrum.agent.state import PARTIAL_CONTRACT

    assert {"assignments", "quant", "general"} <= set(PARTIAL_CONTRACT)
    # 契约必须显式声明下游行为，不留模糊
    assert "不计" in PARTIAL_CONTRACT["assignments"] or "unassigned" in PARTIAL_CONTRACT["assignments"]


# --------------------------------------------------------------------------- #
# SOP 顺序与确定性兜底（阶段 3 出口验收）
# --------------------------------------------------------------------------- #
def test_pipeline_sop_order_tabular(det, xlsx_path):
    """表格来源跑完整 10 节点 SOP，顺序即图结构。"""
    from smartrum.agent.flows.pipeline import run_one

    r = run_one([xlsx_path])
    names = [m.name for m in r.meta]
    assert names == [
        "Load", "ImageCalib", "Baseline", "DetectPeaks",
        "Assign", "Anomaly", "FPInvert", "Quant", "QC", "Render", "Interpret", "Report",
    ]
    assert all(m.ok for m in r.meta), [(m.name, m.ok, m.warnings) for m in r.meta if not m.ok]


def test_deterministic_run_stable_across_5_runs(det, xlsx_path):
    """验收：连续 5 次运行，节点顺序与归属/定量结果一致（确定性兜底）。"""
    from smartrum.agent.flows.pipeline import run_one

    runs = [run_one([xlsx_path]) for _ in range(5)]

    # 节点顺序一致
    traces = [[m.name for m in r.meta] for r in runs]
    assert all(t == traces[0] for t in traces)

    # 主元素每次都在（Fe/Ca）
    for r in runs:
        els = {a.element for a in r.assignments if a.element}
        assert "Fe" in els and "Ca" in els

    # 定量浓度逐元素完全一致（纯确定性，bit-for-bit）
    quants = [tuple(round(q.concentration, 6) for q in r.quant) for r in runs]
    assert all(q == quants[0] for q in quants)

    # 每次都产出完整报告
    assert all(r.report is not None for r in runs)


# --------------------------------------------------------------------------- #
# 报告产物 + state.json 往返
# --------------------------------------------------------------------------- #
def test_report_and_state_roundtrip(det, xlsx_path, tmp_path):
    """run_one 产出完整报告 + PNG；state.json 往返无损（断点续跑/评测回放基础）。"""
    from smartrum.agent.flows.pipeline import run_one
    from smartrum.agent.state import SharedState

    r = run_one([xlsx_path])
    assert r.report is not None
    assert r.plot_path and Path(r.plot_path).exists()

    p = tmp_path / "state.json"
    r.save(p)
    loaded = SharedState.load(p)

    assert loaded.sample_id == r.sample_id
    assert len(loaded.peaks) == len(r.peaks)
    assert {a.element for a in loaded.assignments if a.element} == \
           {a.element for a in r.assignments if a.element}
    assert loaded.report is not None
    assert loaded.qc is not None


# --------------------------------------------------------------------------- #
# U#8 半成功契约：未归属峰不按 0 计入定量
# --------------------------------------------------------------------------- #
def test_u8_unassigned_excluded_from_quant(det):
    """U#8：UNASSIGNED 的归属不进入定量（不作为 0 占位）。

    直接构造含一个 Fe 主峰 + 一个未归属峰的 state，跑 QuantNode，
    断言只有 Fe 进定量、且浓度非 0。
    """
    from smartrum.agent.flows.nodes import QuantNode
    from smartrum.agent.state import SharedState
    from smartrum.models import Confidence, ElementAssignment, Peak, Spectrum

    energy = [round(0.01 * i, 3) for i in range(1000)]
    state = SharedState(sample_id="u8", input_paths=[])
    state.spectrum = Spectrum(sample_id="u8", energy_kev=energy, counts=[0.0] * 1000)
    state.baseline = [0.0] * 1000
    state.peaks = [
        Peak(index=0, center_kev=6.404, height=1000.0, fwhm_kev=0.15,
             area=150.0, net_counts=10000.0, snr=30.0, local_noise_std=3.0),
        Peak(index=1, center_kev=9.0, height=50.0, fwhm_kev=0.15,
             area=7.0, net_counts=500.0, snr=6.0, local_noise_std=3.0),
    ]
    state.assignments = [
        ElementAssignment(peak_idx=0, element="Fe", line="Ka1",
                         theoretical_kev=6.404, confidence=Confidence.CONFIRMED),
        ElementAssignment(peak_idx=1, element="",
                         confidence=Confidence.UNASSIGNED, note="无候选"),
    ]

    qn = QuantNode()
    shared = state.to_shared_dict()
    qn.post(shared, qn.prep(shared), qn.exec(shared["state"]))
    qs = shared["state"].quant

    assert [q.element for q in qs] == ["Fe"], "未归属峰不得作为 0 计入定量"
    assert all(q.concentration > 0 for q in qs)


def test_u8_unassigned_warned_in_assign_meta(det, xlsx_path):
    """真实跑批里若有未归属峰，Assign 节点 meta 留 warning（U#8 partial 留痕）。"""
    from smartrum.agent.flows.pipeline import run_one

    r = run_one([xlsx_path])
    unassigned = [a for a in r.assignments if not a.element]
    if unassigned:  # 真实样本通常有未解析峰
        am = next(m for m in r.meta if m.name == "Assign")
        assert any("未归属" in w for w in am.warnings)


# --------------------------------------------------------------------------- #
# U#9 批量隔离：多样品独立 SharedState，无别名串台
# --------------------------------------------------------------------------- #
def test_u9_batch_isolation(det, xlsx_path):
    """U#9：run_batch 每样品独立 SharedState，peaks/assignments 不互为别名。"""
    from smartrum.agent.flows.pipeline import run_batch

    items = [
        {"input_paths": [xlsx_path], "sample_id": "A"},
        {"input_paths": [xlsx_path], "sample_id": "B"},
    ]
    res = run_batch(items)
    assert len(res) == 2
    a, b = res

    # 独立实例，关键可变对象不互为别名
    assert a is not b
    assert a.peaks is not b.peaks
    assert a.assignments is not b.assignments
    assert a.spectrum is not b.spectrum

    # 各自完整报告
    assert a.report is not None and b.report is not None

    # 改 a 的可变对象不影响 b（无共享引用）
    n_b = len(b.assignments)
    a.assignments.clear()
    assert len(b.assignments) == n_b, "b 的 assignments 被 a 的改动波及（串台）"


# --------------------------------------------------------------------------- #
# PNG → needs_calib 回退路径
# --------------------------------------------------------------------------- #
@pytest.mark.filterwarnings("ignore:Flow ends:UserWarning")  # needs_calib 处有意终止
def test_png_triggers_needs_calib(det, png_path):
    """PNG 输入：Load→ImageCalib 判 needs_calib，流程在第二节点终止（UI 回退）。"""
    from smartrum.agent.flows.pipeline import run_one

    r = run_one([png_path])
    names = [m.name for m in r.meta]
    assert names == ["Load", "ImageCalib"]
    assert r.report is None  # 流程未跑完
    ic = next(m for m in r.meta if m.name == "ImageCalib")
    assert ic.ok is False
    assert any("手填标定" in w for w in ic.warnings)


@pytest.fixture
def synth_state():
    """合成 state：3 个已知能量峰（Ca3.69/Fe6.40/Zn8.64），供 LLM emit 精确对应。"""
    from smartrum.agent.state import SharedState
    from smartrum.models import Peak, Spectrum

    e = [round(0.01 * i, 3) for i in range(1000)]
    state = SharedState(sample_id="synth", input_paths=[])
    state.spectrum = Spectrum(sample_id="synth", energy_kev=e, counts=[0.0] * 1000)
    state.baseline = [0.0] * 1000
    state.peaks = [
        Peak(index=0, center_kev=3.692, height=500.0, fwhm_kev=0.15,
             area=75.0, net_counts=5000.0, snr=25.0, local_noise_std=2.0),
        Peak(index=1, center_kev=6.404, height=300.0, fwhm_kev=0.15,
             area=45.0, net_counts=3000.0, snr=20.0, local_noise_std=2.0),
        Peak(index=2, center_kev=8.638, height=120.0, fwhm_kev=0.15,
             area=18.0, net_counts=1200.0, snr=12.0, local_noise_std=2.0),
    ]
    return state


def test_assign_node_deterministic_authoritative(det, synth_state):
    """宪法 v2.1 原则 I：归属始终由 E.assign_elements() 确定性给出（含 U#3 假峰剔除），
    LLM 不参与归属。无 key 时 initial_guess=None、degraded=False（非降级）。"""
    from smartrum.agent.flows.nodes import AssignNode
    from smartrum.core import elements as E

    an = AssignNode()
    exec_res = an.exec(synth_state)

    asgn, arts, off = E.assign_elements(
        synth_state.peaks,
        energy_uncalibrated=synth_state.spectrum.energy_uncalibrated,
    )
    assert [a.peak_idx for a in synth_state.assignments] == [a.peak_idx for a in asgn]
    assert [a.element for a in synth_state.assignments] == [a.element for a in asgn]
    assert synth_state.energy_offset == off
    assert len(synth_state.artifact_peaks) == len(arts)
    # 无 key：不调 LLM，归属即确定性终态
    assert synth_state.initial_guess is None
    assert exec_res["degraded"] is False
    assert exec_res["n_turns"] == 0


# --------------------------------------------------------------------------- #
# InterpretNode（LLM 数据解读，报告末尾段落）
# --------------------------------------------------------------------------- #
def test_interpret_node_no_key_skips(det, xlsx_path):
    """无 API key：interpretation=None + meta 留 warning，流程不挂。"""
    from smartrum.agent.flows.pipeline import run_one

    r = run_one([xlsx_path])
    assert r.interpretation is None
    m = next(x for x in r.meta if x.name == "Interpret")
    assert any("无 API key" in w for w in m.warnings)


# --------------------------------------------------------------------------- #
# 真实 LLM 路径（非确定性，默认跳过；显式开启才跑）
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(
    not os.getenv("SMARTRUM_RUN_LLM_TESTS"),
    reason="需 SMARTRUM_RUN_LLM_TESTS=1 才跑真实 LLM（非确定性，默认跳过）",
)
def test_llm_path_produces_report(xlsx_path):
    """验收（需真实 LLM，tier_c）：AssignNode 走 ReAct 产 initial_guess（归属已确定性）；FP 跑通、报告齐全。"""
    from smartrum.agent.flows.pipeline import run_one

    if not get_settings().llm_api_key:
        pytest.skip("未配置 DEEPSEEK_API_KEY")
    r = run_one([xlsx_path])
    assert r.report is not None
    am = next(m for m in r.meta if m.name == "Assign")
    assert am.ok
    assert am.n_turns >= 1, "ReAct 轮数应入 NodeMeta"


# --------------------------------------------------------------------------- #
# 6.3 Agent 评测：SOP/报告/QC 完整性 + 平均轮数/token → eval.json
# --------------------------------------------------------------------------- #
def test_eval_writes_eval_json(det, xlsx_path, tmp_path):
    """run_eval 跑 N 次，写 eval.json，断言 SOP 完整/不跳 QC/report 齐全 + 平均指标。"""
    import json

    from smartrum.eval import run_eval

    summary = run_eval(n=3, input_path=xlsx_path, out_path=tmp_path / "eval.json")

    # 整体断言（6.3：每次都按 SOP 完成、不跳 QC、report 字段齐全）
    assert summary["n"] == 3
    assert summary["all_sop_complete"], "应有 run 未完成全 SOP"
    assert summary["no_qc_skipped"], "应有 run 跳过 QC"
    assert summary["all_report_complete"], "应有 run report 字段不全"
    assert summary["llm_mode"] is False  # det 强制确定性

    # 平均指标字段（计划要求记录平均轮数/token）
    for k in ("avg_n_turns", "avg_tokens_in", "avg_tokens_out", "total_tokens",
              "estimated_cost_yuan", "avg_wall_s"):
        assert k in summary

    p = tmp_path / "eval.json"
    assert p.exists()
    data = json.loads(p.read_text(encoding="utf-8"))
    assert len(data["runs"]) == 3
    for r in data["runs"]:
        assert r["sop_complete"]
        assert r["report_complete"]
        assert r["no_qc_skip"]
        assert r["qc_present"]


# --------------------------------------------------------------------------- #
# FPInvertNode（Tier C 物理反演路由）
# --------------------------------------------------------------------------- #
@pytest.fixture
def fp_env(monkeypatch, tmp_path):
    """开 FP Tier C（tube_kv=30）+ tmp 输出。"""
    import smartrum.agent.state as st
    import smartrum.config as cfg
    s = get_settings()
    monkeypatch.setattr(s, "quant_tier", "tier_c")
    monkeypatch.setattr(s, "fp_tube_kv", 30.0)
    monkeypatch.setattr(s, "llm_api_key", "")
    monkeypatch.setattr(s, "output_dir", tmp_path)
    monkeypatch.setattr(cfg, "get_settings", lambda: s)
    monkeypatch.setattr(st, "get_settings", lambda: s)
    return s


def _state_with_fe_cr_ni_peaks():
    """Fe/Cr/Ni Ka1 峰+归属；net_counts 来自 forward_model（物理一致，tube_kv=30）。"""
    import xraylib
    from smartrum.core.fp import forward_model
    from smartrum.models import (Confidence, ElementAssignment, InstrumentParams,
                                  Layer, Peak, Spectrum, Structure)

    known = {"Fe": 0.7, "Cr": 0.2, "Ni": 0.1}
    inst = InstrumentParams(tube_kv=30.0)
    lines = [(26, xraylib.KA1_LINE), (24, xraylib.KA1_LINE), (28, xraylib.KA1_LINE)]
    fwd = forward_model(Structure(layers=[Layer(composition=known)]), inst, lines)
    zpk = [(24, 5.415), (26, 6.404), (28, 7.478)]
    peaks, asgn = [], []
    for i, (z, kev) in enumerate(zpk):
        nc = fwd[(z, xraylib.KA1_LINE)]
        peaks.append(Peak(index=i, center_kev=kev, height=nc, fwhm_kev=0.15,
                          area=nc * 0.15, net_counts=nc, snr=100.0, local_noise_std=1.0))
        asgn.append(ElementAssignment(peak_idx=i, element=xraylib.AtomicNumberToSymbol(z),
                                       line="Ka1", theoretical_kev=kev, delta_kev=0.0,
                                       confidence=Confidence.TENTATIVE, consistency_ok=True, note=""))
    from smartrum.agent.state import SharedState
    state = SharedState(sample_id="fp")
    state.spectrum = Spectrum(sample_id="fp", energy_kev=[0.0, 1.0, 2.0], counts=[1.0, 1.0, 1.0])
    state.peaks = peaks
    state.assignments = asgn
    return state


def test_fpinvert_tier_c_recovers(fp_env):
    """tier_c：FPInvert 跑 invert → quant(tier_c)+structure，主量回收。"""
    from smartrum.agent.flows.nodes import FPInvertNode

    state = _state_with_fe_cr_ni_peaks()
    shared = state.to_shared_dict()
    nd = FPInvertNode()
    exec_res = nd.exec(state)
    nd.post(shared, nd.prep(shared), exec_res)
    assert exec_res["action"] == "tier_c"
    assert state.quant and state.quant[0].tier.value == "tier_c"
    assert state.structure is not None
    comp = state.structure.layers[0].composition
    assert abs(comp["Fe"] - 0.7) < 0.05, comp


def test_fpinvert_tier_a_skips(det):
    """quant_tier=tier_a（默认）：跳过 FP，不告警、不改 quant。"""
    from smartrum.agent.flows.nodes import FPInvertNode

    state = _state_with_fe_cr_ni_peaks()
    exec_res = FPInvertNode().exec(state)
    assert exec_res["action"] == "tier_a"
    assert exec_res["degraded"] is False
    assert state.quant == []  # 未跑 FP


def test_fpinvert_tier_c_no_peaks_falls_back(fp_env):
    """tier_c 但无峰/归属 → 降级 tier_a + 告警。"""
    from smartrum.agent.flows.nodes import FPInvertNode
    from smartrum.agent.state import SharedState

    state = SharedState(sample_id="empty")  # 无 peaks/assignments
    shared = state.to_shared_dict()
    nd = FPInvertNode()
    exec_res = nd.exec(state)
    nd.post(shared, nd.prep(shared), exec_res)
    assert exec_res["action"] == "tier_a"
    assert exec_res["degraded"] is True
    m = state.meta[-1]
    assert m.name == "FPInvert" and any("降级" in w for w in m.warnings)


# --------------------------------------------------------------------------- #
# 多层 FP（阶段 10）：FPInvertNode 多层路由 + 降级（T011）+ 单层路由回归（T015）
# --------------------------------------------------------------------------- #
def _state_with_cu_fe_multilayer():
    """合成双层 state：Cu 1μm 镀层 + Fe 基底，net_counts 来自 forward_model_multilayer。"""
    import xraylib
    from smartrum.core.fp import forward_model_multilayer
    from smartrum.agent.state import SharedState
    from smartrum.models import (
        Confidence, ElementAssignment, InstrumentParams, Layer, Peak, Spectrum, Structure,
    )

    inst = InstrumentParams(tube_kv=30.0)
    line_specs = [(29, xraylib.KA1_LINE, "Ka1", 8.047),
                  (29, xraylib.KB1_LINE, "Kb1", 8.905),
                  (26, xraylib.KA1_LINE, "Ka1", 6.404),
                  (26, xraylib.KB1_LINE, "Kb1", 7.058)]
    lines = [(z, macro) for z, macro, _, _ in line_specs]
    true_struct = Structure(layers=[
        Layer(composition={"Cu": 1.0}, thickness_um=1.0),
        Layer(composition={"Fe": 1.0}, thickness_um=0.0),
    ])
    fwd = forward_model_multilayer(true_struct, inst, lines)
    state = SharedState(sample_id="mlfp")
    state.spectrum = Spectrum(sample_id="mlfp", energy_kev=[0.0, 1.0, 2.0], counts=[1.0, 1.0, 1.0])
    for i, (z, macro, line, kev) in enumerate(line_specs):
        nc = fwd[(z, macro)]
        el = xraylib.AtomicNumberToSymbol(z)
        state.peaks.append(Peak(index=i, center_kev=kev, height=nc, fwhm_kev=0.15,
                                area=nc * 0.15, net_counts=nc, snr=100.0, local_noise_std=1.0))
        state.assignments.append(ElementAssignment(peak_idx=i, element=el, line=line,
                                                   theoretical_kev=kev,
                                                   confidence=Confidence.TENTATIVE,
                                                   consistency_ok=True, note=""))
    return state


def test_fpinvert_multilayer_recovers(fp_env):
    """多层 FP：declared_layers Cu|Fe -> 多层反演，恢复 Cu 镀层厚度 + 各层成分（守 SC-001）。"""
    from smartrum.agent.flows.nodes import FPInvertNode
    from smartrum.models import LayerSpec

    state = _state_with_cu_fe_multilayer()
    state.declared_layers = LayerSpec(n_layers=2, layer_elements=[["Cu"], ["Fe"]])
    shared = state.to_shared_dict()
    nd = FPInvertNode()
    exec_res = nd.exec(state)
    nd.post(shared, nd.prep(shared), exec_res)
    assert exec_res["action"] == "tier_c"
    assert exec_res.get("multilayer") is True
    assert not exec_res["degraded"]
    assert len(state.structure.layers) == 2
    top, sub = state.structure.layers
    assert abs(top.thickness_um - 1.0) / 1.0 <= 0.20, top.thickness_um
    assert top.composition.get("Cu", 0) > 0.95
    assert sub.composition.get("Fe", 0) > 0.95
    notes = [q.note for q in state.quant]
    assert any("层1" in n for n in notes) and any("基底" in n for n in notes)


def test_fpinvert_multilayer_no_peaks_degrades(fp_env):
    """多层声明但无峰/归属 -> 降级 tier_a（SC-004，不崩）。"""
    from smartrum.agent.flows.nodes import FPInvertNode
    from smartrum.agent.state import SharedState
    from smartrum.models import LayerSpec

    state = SharedState(sample_id="empty")  # 无 peaks/assignments
    state.declared_layers = LayerSpec(n_layers=2, layer_elements=[["Cu"], ["Fe"]])
    exec_res = FPInvertNode().exec(state)
    assert exec_res["action"] == "tier_a"
    assert exec_res["degraded"]


def test_fpinvert_multilayer_invalid_element_degrades_to_single(fp_env):
    """多层声明含非法元素 -> 多层反演抛异常 -> 降级单层 bulk（SC-004，warning 留痕）。"""
    from smartrum.agent.flows.nodes import FPInvertNode
    from smartrum.models import LayerSpec

    state = _state_with_cu_fe_multilayer()
    state.declared_layers = LayerSpec(n_layers=2, layer_elements=[["Xx"], ["Fe"]])
    shared = state.to_shared_dict()
    nd = FPInvertNode()
    exec_res = nd.exec(state)
    nd.post(shared, nd.prep(shared), exec_res)
    assert exec_res["action"] in ("tier_c", "tier_a")
    assert exec_res["degraded"]
    m = state.meta[-1]
    assert m.name == "FPInvert" and any("降级" in w for w in m.warnings)


def test_fpinvert_no_declared_layers_uses_single_path(fp_env):
    """T015 单层回归：declared_layers=None -> 单层 bulk 反演（非多层），结构 1 层（FR-006）。"""
    from smartrum.agent.flows.nodes import FPInvertNode

    state = _state_with_fe_cr_ni_peaks()
    assert state.declared_layers is None  # 默认 None
    shared = state.to_shared_dict()
    nd = FPInvertNode()
    exec_res = nd.exec(state)
    nd.post(shared, nd.prep(shared), exec_res)
    assert exec_res["action"] == "tier_c"
    assert not exec_res.get("multilayer", False)
    assert len(state.structure.layers) == 1  # 单层 bulk
    assert state.structure.layers[0].thickness_um == 0.0

# --------------------------------------------------------------------------- #
# 多层 edge case 降级（T022）：极薄镀层 / 元素重叠 / 单层误声明多层 -> 降级
# --------------------------------------------------------------------------- #
def _ml_state_from_measured(measured, line_specs):
    """从 measured 强度 + line_specs[(z, macro, line, kev)] 构建 state（peaks+assignments）。"""
    import xraylib
    from smartrum.agent.state import SharedState
    from smartrum.models import Confidence, ElementAssignment, Peak, Spectrum

    state = SharedState(sample_id="mledge")
    state.spectrum = Spectrum(sample_id="mledge", energy_kev=[0.0, 1.0, 2.0], counts=[1.0, 1.0, 1.0])
    for i, (z, macro, line, kev) in enumerate(line_specs):
        nc = max(float(measured.get((z, macro), 0.0)), 1e-9)
        el = xraylib.AtomicNumberToSymbol(z)
        state.peaks.append(Peak(index=i, center_kev=kev, height=nc, fwhm_kev=0.15,
                                area=nc * 0.15, net_counts=nc, snr=100.0, local_noise_std=1.0))
        state.assignments.append(ElementAssignment(peak_idx=i, element=el, line=line,
                                                   theoretical_kev=kev,
                                                   confidence=Confidence.TENTATIVE,
                                                   consistency_ok=True, note=""))
    return state


def test_fpinvert_multilayer_thin_coating_degrades(fp_env):
    """极薄镀层（Cu 0.005μm < 下限 0.01）-> 反演厚度撞下限 -> 降级（spec Edge Cases）。"""
    import xraylib
    from smartrum.core.fp import forward_model_multilayer
    from smartrum.agent.flows.nodes import FPInvertNode
    from smartrum.models import LayerSpec, Layer, Structure, InstrumentParams

    inst = InstrumentParams(tube_kv=30.0)
    ls = [(29, xraylib.KA1_LINE, "Ka1", 8.047), (29, xraylib.KB1_LINE, "Kb1", 8.905),
          (26, xraylib.KA1_LINE, "Ka1", 6.404), (26, xraylib.KB1_LINE, "Kb1", 7.058)]
    lines = [(z, m) for z, m, _, _ in ls]
    measured = forward_model_multilayer(Structure(layers=[
        Layer(composition={"Cu": 1.0}, thickness_um=0.005),
        Layer(composition={"Fe": 1.0}, thickness_um=0.0)]), inst, lines)
    state = _ml_state_from_measured(measured, ls)
    state.declared_layers = LayerSpec(n_layers=2, layer_elements=[["Cu"], ["Fe"]])
    shared = state.to_shared_dict()
    exec_res = FPInvertNode().exec(state)
    FPInvertNode().post(shared, state, exec_res)  # noqa: post 用 prep_res
    assert exec_res["degraded"], "极薄镀层应降级"
    assert any("降级" in w for w in state.meta[-1].warnings)


def test_fpinvert_multilayer_element_overlap_degrades(fp_env):
    """元素重叠（Cu 在两层）-> 层间不可分 -> 降级（spec Edge Cases）。"""
    import xraylib
    from smartrum.core.fp import forward_model
    from smartrum.agent.flows.nodes import FPInvertNode
    from smartrum.models import LayerSpec, Layer, Structure, InstrumentParams

    inst = InstrumentParams(tube_kv=30.0)
    ls = [(29, xraylib.KA1_LINE, "Ka1", 8.047), (29, xraylib.KB1_LINE, "Kb1", 8.905)]
    lines = [(z, m) for z, m, _, _ in ls]
    measured = forward_model(Structure(layers=[Layer(composition={"Cu": 1.0})]), inst, lines)
    state = _ml_state_from_measured(measured, ls)
    state.declared_layers = LayerSpec(n_layers=2, layer_elements=[["Cu"], ["Cu"]])
    exec_res = FPInvertNode().exec(state)
    assert exec_res["degraded"], "元素重叠应降级"
    assert any("重叠" in w for w in exec_res.get("warnings", []))


def test_fpinvert_multilayer_misdeclared_degrades(fp_env):
    """单层误声明多层（声明 Cu|Fe 但样品纯 Fe 无 Cu）-> Cu 厚度撞下限 -> 降级。"""
    import xraylib
    from smartrum.core.fp import forward_model
    from smartrum.agent.flows.nodes import FPInvertNode
    from smartrum.models import LayerSpec, Layer, Structure, InstrumentParams

    inst = InstrumentParams(tube_kv=30.0)
    ls = [(26, xraylib.KA1_LINE, "Ka1", 6.404), (26, xraylib.KB1_LINE, "Kb1", 7.058)]
    lines = [(z, m) for z, m, _, _ in ls]
    measured = forward_model(Structure(layers=[Layer(composition={"Fe": 1.0})]), inst, lines)
    state = _ml_state_from_measured(measured, ls)
    state.declared_layers = LayerSpec(n_layers=2, layer_elements=[["Cu"], ["Fe"]])
    exec_res = FPInvertNode().exec(state)
    assert exec_res["degraded"], "误声明多层应降级"



# --------------------------------------------------------------------------- #
# AnomalyDetectorNode（阶段 9 异常检测）
# --------------------------------------------------------------------------- #
def test_anomaly_tier_a_skips(det, synth_state):
    """tier_a 默认：AnomalyDetector 跳过，不跑 LLM、不告警。"""
    from smartrum.agent.flows.nodes import AnomalyDetectorNode
    shared = synth_state.to_shared_dict()
    nd = AnomalyDetectorNode()
    exec_res = nd.exec(synth_state)
    nd.post(shared, nd.prep(shared), exec_res)
    assert exec_res["degraded"] is False
    assert synth_state.anomaly is None
    m = synth_state.meta[-1]
    assert m.name == "Anomaly" and m.warnings == []
