"""报告层回归测试（阶段 4 验收）。

验收点：默认模板出 PDF 含全部 PRD 区块；换模板后数据齐全；中文正常显示
（WeasyPrint 字体配置）。PDF 走 WeasyPrint，render.py 的 macOS Homebrew
lib shim 使其本机可跑。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from smartrum.config import get_settings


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


@pytest.fixture
def report(det):
    """跑确定性全流程，取 AnalysisReport。"""
    from smartrum.agent.flows.pipeline import run_one

    xlsx = str(get_settings().samples_dir / "XRF光谱数据.xlsx")
    return run_one([xlsx]).report


@pytest.fixture
def ctx(report):
    from smartrum.report.context import build

    return build(report, created_at="2026-07-06 12:00")


# --------------------------------------------------------------------------- #
# context
# --------------------------------------------------------------------------- #
def test_context_has_all_whitelist_fields(ctx):
    """context 覆盖模板字段白名单全部顶层键。"""
    assert {"sample", "spectrum", "plot_b64", "assignments", "quant",
            "qc", "artifact_peaks", "summary"} <= set(ctx)
    assert ctx["sample"]["sample_id"]
    assert ctx["sample"]["detector_label"]  # 中文标签化
    assert ctx["summary"]["n_elements"] > 0
    assert ctx["summary"]["quant_sum"]  # 归一到 ~100


def test_context_assignments_sorted_and_labeled(ctx):
    """定性按理论能量升序、仅已归属、带中文置信标签。"""
    kevs = [float(a["theoretical_kev"]) for a in ctx["assignments"]]
    assert kevs == sorted(kevs)
    assert all(a["element"] for a in ctx["assignments"])
    labels = {a["confidence_label"] for a in ctx["assignments"]}
    assert labels <= {"确认", "暂定", "未归属", "假峰"}


def test_context_plot_b64_is_data_uri(ctx):
    assert ctx["plot_b64"].startswith("data:image/png;base64,")


def test_context_includes_interpretation_key(ctx):
    """build() 暴露 interpretation 键（确定性路径无 key → None）。"""
    assert "interpretation" in ctx
    assert ctx["interpretation"] is None


def test_render_html_interpretation_section(ctx):
    """interpretation 存在时渲染「数据解读与发现」节（default+custom）；None 时省略。"""
    from smartrum.report.render import render_html

    interp = {"overview": "Fe 为主量元素。", "findings": ["Kβ/Kα 比例吻合"],
              "anomalies": ["能量轴未标定"], "degraded": False, "note": ""}
    for tpl in ("default", "custom"):
        html = render_html({**ctx, "interpretation": interp}, tpl)
        assert "数据解读与发现" in html, tpl
        assert "Fe 为主量元素" in html, tpl
        assert "Kβ/Kα 比例吻合" in html, tpl
    # None 时不出现该节
    assert "数据解读与发现" not in render_html({**ctx, "interpretation": None}, "default")


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
def test_render_html_contains_all_prd_sections(ctx):
    """默认模板 HTML 含全部 PRD 区块（中文）。"""
    from smartrum.report.render import render_html

    html = render_html(ctx)
    for section in ["XRF 光谱分析报告", "样品编号", "光谱图",
                    "定性分析结果", "定量分析结果", "质控信息", "检出限"]:
        assert section in html, f"缺区块: {section}"
    assert ctx["sample"]["sample_id"] in html


def test_render_html_autoescapes_lt_in_notes(report):
    """note 含 <（如「可能<LOD」）必须转义，否则破坏 HTML/PDF。"""
    from smartrum.report.context import build
    from smartrum.report.render import render_html

    a = next(a for a in report.assignments if a.element)
    a.note = "测试<LOD"
    html = render_html(build(report, created_at="2026-07-06 12:00"))
    assert "测试&lt;LOD" in html
    assert "测试<LOD" not in html  # 无未转义的原始 <


def test_available_templates_lists_default_and_custom():
    from smartrum.report.render import available_templates

    names = available_templates()
    assert "default" in names
    assert "custom" in names
    assert names[0] == "default"


# --------------------------------------------------------------------------- #
# PDF（WeasyPrint 端到端）
# --------------------------------------------------------------------------- #
def test_render_pdf_default_valid_with_chinese(ctx, tmp_path):
    """默认模板出 PDF：合法 %PDF、多页、文本层含全部 PRD 区块中文。

    PDF 渲染在子进程隔离执行（见 _pdf.isolated_render_pdf）：规避 macOS 上主进程
    累积 C 扩展状态后 pango get_first_line 偶发 segfault。
    """
    import io

    from pypdf import PdfReader

    from tests._pdf import isolated_render_pdf

    raw = isolated_render_pdf(ctx, "default")
    assert raw[:4] == b"%PDF", "非合法 PDF"
    assert len(raw) > 50_000  # 字体+图内嵌，不会太小

    txt = "\n".join(p.extract_text() for p in PdfReader(io.BytesIO(raw)).pages)
    for section in ["XRF 光谱分析报告", "样品编号", "定性分析结果",
                    "定量分析结果", "质控信息", "检出限"]:
        assert section in txt, f"PDF 文本层缺: {section}（中文未正常落地）"


def test_render_pdf_custom_template(ctx, tmp_path):
    """换 custom 模板仍出合法 PDF、数据齐全。"""
    import io

    from pypdf import PdfReader

    from tests._pdf import isolated_render_pdf

    raw = isolated_render_pdf(ctx, "custom")
    assert raw[:4] == b"%PDF"
    txt = "\n".join(p.extract_text() for p in PdfReader(io.BytesIO(raw)).pages)
    assert ctx["sample"]["sample_id"] in txt
    # custom 是简版双栏，标题带「简版报告」
    assert "简版报告" in txt


# --------------------------------------------------------------------------- #
# 字体子集（U#11）
# --------------------------------------------------------------------------- #
def test_font_subset_has_cjk():
    """子集字体存在且含报告关键用字（中文不致出方块）。"""
    from fontTools.ttLib import TTFont

    p = Path(__file__).resolve().parents[1] / "src" / "smartrum" / "report" / "fonts" / "report-cjk.subset.ttf"
    assert p.exists(), "子集字体未生成"
    cmap = TTFont(str(p)).getBestCmap()
    for c in "样品分析报告光谱图定性定量质控检出限置信度":
        assert ord(c) in cmap, f"子集字体缺字: {c}"
