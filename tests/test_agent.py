"""Agent 编排层回归测试（阶段 3 出口验收 + U#8/U#9 契约）。

默认全走确定性兜底（无 LLM key），保证测试可离线复现。
LLM 路径用 SMARTRUM_RUN_LLM_TESTS=1 显式开启，默认跳过。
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
    """表格来源跑完整 9 节点 SOP，顺序即图结构。"""
    from smartrum.agent.flows.pipeline import run_one

    r = run_one([xlsx_path])
    names = [m.name for m in r.meta]
    assert names == [
        "Load", "ImageCalib", "Baseline", "DetectPeaks",
        "Assign", "Quant", "QC", "Render", "Report",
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


# --------------------------------------------------------------------------- #
# LLM 路径（非确定性，默认跳过；显式开启才跑）
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(
    not os.getenv("SMARTRUM_RUN_LLM_TESTS"),
    reason="需 SMARTRUM_RUN_LLM_TESTS=1 才跑 LLM 路径（非确定性，默认跳过）",
)
def test_llm_path_produces_report(xlsx_path):
    """验收（需 LLM）：有 key 时 AssignNode 走 ReAct，仍产出完整报告。

    注：ReAct 轮数指标当前未写入 NodeMeta（meta 仅有 tokens_in/out），
    该项指标待后续在 NodeMeta 增加 n_turns 字段后补断言。
    """
    from smartrum.agent.flows.pipeline import run_one

    if not get_settings().llm_api_key:
        pytest.skip("未配置 DEEPSEEK_API_KEY")
    r = run_one([xlsx_path])
    assert r.report is not None
    am = next(m for m in r.meta if m.name == "Assign")
    assert am.ok
