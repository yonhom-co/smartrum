"""端到端回归（阶段 6.2）。

固定输入 `data/samples/XRF光谱数据.xlsx`（与 PNG）：
- 定性含预期主元素（Fe/Ca）。
- 定量 Tier A 和 ≈ 100%（容差 ±5）。
- PDF 生成成功且含关键字段（样品信息/定性/定量/质控）。
xlsx 与 image 两条路径都覆盖。默认确定性路径（无 LLM key），保证可离线复现。
"""

from __future__ import annotations

import pytest

from smartrum.config import get_settings
from smartrum.io.image import Calibration, load_image
from smartrum.report.context import build as build_report_context


# 回归 PNG 标定（同 test_io：曲线 bbox + xlsx 能量范围反推）
_PNG_CAL = Calibration(
    x_px0=40, x_kev0=0.0, x_px1=343, x_kev1=20.47,
    y_px0=24, y_val0=120000.0, y_px1=173, y_val1=0.0, y_is_log=False,
)


@pytest.fixture
def det(monkeypatch, tmp_path):
    """强制确定性路径 + tmp 输出（与 test_agent 同款）。"""
    import smartrum.agent.state as st
    import smartrum.config as cfg

    s = get_settings()
    monkeypatch.setattr(s, "llm_api_key", "")
    monkeypatch.setattr(s, "quant_tier", "tier_a")  # 防御：强制 Tier A，免疫前序 tier_c 泄漏
    monkeypatch.setattr(s, "output_dir", tmp_path)
    monkeypatch.setattr(cfg, "get_settings", lambda: s)
    monkeypatch.setattr(st, "get_settings", lambda: s)
    return s


def _assert_main_elements(state):
    """定性应含 Fe、Ca（回归样本主元素）。"""
    els = {a.element for a in state.assignments if a.element}
    assert "Fe" in els, f"缺 Fe：{sorted(els)}"
    assert "Ca" in els, f"缺 Ca：{sorted(els)}"


def _assert_quant_near_100(state, tol=5.0):
    """Tier A 半定量应归一到 ≈100 wt%。"""
    assert state.quant, "定量结果为空"
    assert state.quant[0].tier.value == "tier_a"
    total = sum(q.concentration for q in state.quant)
    assert abs(total - 100.0) < tol, f"定量和应≈100%，实际 {total:.2f}"


def _assert_pdf_has_key_fields(state, tmp_path):
    """PDF 生成成功且文本层含样品信息/定性/定量/质控关键字段。

    渲染在子进程隔离执行：规避 macOS 主进程累积 C 扩展状态后 pango segfault。
    """
    import io

    from pypdf import PdfReader

    from tests._pdf import isolated_render_pdf

    assert state.report is not None
    ctx = build_report_context(state.report, created_at="2026-07-06 12:00")
    raw = isolated_render_pdf(ctx, "default")
    assert raw[:4] == b"%PDF"
    txt = "\n".join(p.extract_text() for p in PdfReader(io.BytesIO(raw)).pages)
    assert state.sample_id in txt or "样品" in txt
    for section in ["定性分析结果", "定量分析结果", "质控信息", "检出限"]:
        assert section in txt, f"PDF 缺区块：{section}"
    # 至少一个主元素符号落入文本
    assert any(el in txt for el in ("Fe", "Ca")), "PDF 缺元素符号"


# --------------------------------------------------------------------------- #
# xlsx 路径
# --------------------------------------------------------------------------- #
def test_e2e_xlsx_full_pipeline(det):
    """xlsx → Agent DAG → 定性含 Fe/Ca + 定量和≈100% + PDF 含关键字段。"""
    from smartrum.agent.flows.pipeline import run_one

    xlsx = str(get_settings().samples_dir / "XRF光谱数据.xlsx")
    state = run_one([xlsx])

    names = [m.name for m in state.meta]
    assert names == [
        "Load", "ImageCalib", "Baseline", "DetectPeaks",
        "Assign", "Anomaly", "FPInvert", "Quant", "QC", "Render", "Interpret", "Report",
    ]
    assert all(m.ok for m in state.meta)
    _assert_main_elements(state)
    _assert_quant_near_100(state)
    _assert_pdf_has_key_fields(state, det.output_dir)


# --------------------------------------------------------------------------- #
# image 路径（UI 标定数字化 → preloaded_spectrum → 全流程）
# --------------------------------------------------------------------------- #
def test_e2e_image_full_pipeline(det):
    """PNG → 标定数字化 → preloaded → DAG → 完整报告 + PDF。

    覆盖图像来源端到端（强度不可靠 U#6 → 定量降级，但仍出报告）。
    """
    from smartrum.agent.flows.pipeline import run_one

    png = get_settings().samples_dir / "XRF光谱图.png"
    sp = load_image(png, calibration=_PNG_CAL, sample_id="png-e2e")
    state = run_one([str(png)], preloaded_spectrum=sp, sample_id="png-e2e")

    names = [m.name for m in state.meta]
    assert names == [
        "Load", "ImageCalib", "Baseline", "DetectPeaks",
        "Assign", "Anomaly", "FPInvert", "Quant", "QC", "Render", "Interpret", "Report",
    ]
    assert all(m.ok for m in state.meta)
    # 图像来源标记保留（U#6）
    assert state.spectrum.source.value == "image"
    assert state.spectrum.intensity_unreliable is True
    # 数字化主峰对齐 → 归属应含 Fe
    els = {a.element for a in state.assignments if a.element}
    assert "Fe" in els, f"图像路径缺 Fe：{sorted(els)}"
    _assert_pdf_has_key_fields(state, det.output_dir)


def test_e2e_qc_not_skipped(det):
    """6.3：SOP 不跳过 QC——QC 节点必在轨迹且 ok，report.qc 非空。"""
    from smartrum.agent.flows.pipeline import run_one

    xlsx = str(get_settings().samples_dir / "XRF光谱数据.xlsx")
    state = run_one([xlsx])
    qc_meta = next(m for m in state.meta if m.name == "QC")
    assert qc_meta.ok, "QC 节点被跳过或失败"
    assert state.qc is not None
    assert state.qc.elements, "QC 无元素条目"
    assert 0.0 <= state.qc.overall_confidence <= 1.0
