"""报告上下文组装：AnalysisReport → Jinja 模板可消费的 dict（`report/context.py`）。

职责：
- 模型字段拍平 + 中文标签化（枚举 value→人话）。
- 数值格式化：浓度保留 3 位、LOD 小值科学计数、delta 带 ±。
- 光谱图 PNG 读为 base64 data URI（内嵌 HTML，WeasyPrint 无需外部文件）。
- 暴露给模板的字段即「模板字段白名单」（见 report/README.md）。
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from smartrum.models import (
    AnalysisReport,
    ConcentrationForm,
    Confidence,
    DataSource,
    DetectorType,
    LodBasis,
    QuantTier,
)

# 枚举 → 中文标签
_LABELS = {
    DataSource: {"tabular": "表格", "image": "图像"},
    DetectorType: {"sdd": "硅漂移 SDD", "si_pin": "Si-PIN"},
    ConcentrationForm: {
        "wt%": "重量百分比 wt%",
        "at%": "原子百分比 at%",
        "ppm": "ppm",
        "oxide_wt%": "氧化物 wt%",
    },
    Confidence: {
        "confirmed": "确认",
        "tentative": "暂定",
        "unassigned": "未归属",
        "artifact": "假峰",
    },
    QuantTier: {
        "tier_a": "Tier A（无标样半定量）",
        "tier_b": "Tier B（有标样校准）",
    },
    LodBasis: {"peak_channel": "峰中心道", "fwhm_window": "峰 ± FWHM 窗"},
}


def _label(value: Any) -> str:
    """枚举 value → 中文标签，未知回原 value。"""
    for enum_cls, m in _LABELS.items():
        if isinstance(value, enum_cls):
            return m.get(value.value, value.value)
    return str(value) if value is not None else ""


def _fmt_conc(v: float) -> str:
    """浓度：3 位小数。"""
    try:
        return f"{float(v):.3f}"
    except (TypeError, ValueError):
        return "-"


def _fmt_lod(v: float) -> str:
    """LOD：≥0.01 取 4 位小数，否则科学计数（2 位）。"""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "-"
    if v <= 0:
        return "0"
    if v < 0.01:
        return f"{v:.2e}"
    return f"{v:.4f}"


def _fmt_kev(v: float) -> str:
    try:
        return f"{float(v):.3f}"
    except (TypeError, ValueError):
        return "-"


def _img_b64(path: str | Path | None) -> str:
    """PNG → base64 data URI；路径缺失返回空串。"""
    if not path:
        return ""
    p = Path(path)
    if not p.exists():
        return ""
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build(report: AnalysisReport, *, created_at: str = "") -> dict[str, Any]:
    """AnalysisReport → Jinja 上下文 dict。

    Args:
        report: 全流程产物。
        created_at: 报告生成时间字符串；空则用 report.created_at。

    Returns:
        模板字段白名单 dict（sample / spectrum / plot_b64 / assignments /
        quant / qc / artifact_peaks / summary）。
    """
    sp = report.spectrum
    sp_meta = {
        "sample_id": sp.sample_id,
        "source": sp.source.value,
        "source_label": _label(sp.source),
        "unit": sp.unit,
        "n_channels": sp.n_channels,
        "e_min": _fmt_kev(sp.energy_np[0]) if len(sp.energy_kev) else "-",
        "e_max": _fmt_kev(sp.energy_np[-1]) if len(sp.energy_kev) else "-",
        "energy_uncalibrated": sp.energy_uncalibrated,
        "intensity_unreliable": sp.intensity_unreliable,
        "notes": sp.notes,
    }

    sample = {
        "sample_id": report.sample.sample_id or sp.sample_id,
        "source": report.sample.source.value,
        "source_label": _label(report.sample.source),
        "detector": report.sample.detector.value,
        "detector_label": _label(report.sample.detector),
        "quant_form": report.sample.quant_form.value,
        "quant_form_label": _label(report.sample.quant_form),
        "input_paths": list(report.sample.input_paths),
        "notes": report.sample.notes,
        "created_at": created_at or report.created_at,
    }

    # 定性：按理论能量升序，只列已归属
    assignments = [
        {
            "element": a.element,
            "line": a.line,
            "theoretical_kev": _fmt_kev(a.theoretical_kev),
            "delta_kev": f"{a.delta_kev:+.3f}" if a.delta_kev else "0.000",
            "confidence": a.confidence.value,
            "confidence_label": _label(a.confidence),
            "consistency_ok": a.consistency_ok,
            "note": a.note,
        }
        for a in sorted(
            (a for a in report.assignments if a.element),
            key=lambda a: a.theoretical_kev,
        )
    ]

    # 定量
    quant = [
        {
            "element": q.element,
            "concentration": _fmt_conc(q.concentration),
            "form": q.form.value,
            "form_label": _label(q.form),
            "tier": q.tier.value,
            "tier_label": _label(q.tier),
            "detected": q.detected,
            "layer_idx": q.layer_idx,
            "note": q.note,
        }
        for q in report.quant
    ]

    # 质控
    qc: dict[str, Any] = {}
    if report.qc is not None:
        qc = {
            "overall_confidence": f"{report.qc.overall_confidence:.3f}",
            "calibration_note": report.qc.calibration_note,
            "detector": report.qc.detector.value,
            "detector_label": _label(report.qc.detector),
            "lod_basis": report.qc.lod_basis.value,
            "lod_basis_label": _label(report.qc.lod_basis),
            "elements": [
                {
                    "element": e.element,
                    "lod": _fmt_lod(e.lod),
                    "confidence": f"{e.confidence:.3f}",
                    "detected": e.detected,
                    "note": e.note,
                }
                for e in report.qc.elements
            ],
        }

    artifact_peaks = [
        {
            "center_kev": _fmt_kev(p.center_kev),
            "height": f"{p.height:.1f}",
            "note": p.confidence.value,
        }
        for p in report.artifact_peaks
    ]

    # 多层结构（FPInvert 产出；仅多层时填充）
    structure_ctx = None
    if report.structure is not None and len(report.structure.layers) > 1:
        ls = report.structure.layers
        n = len(ls)
        structure_ctx = {
            "multilayer": True,
            "n_layers": n,
            "layers": [
                {
                    "idx": i,
                    "label": "基底" if (i == n - 1 and lay.thickness_um <= 0) else f"层{i + 1}",
                    "composition": [{"element": el, "concentration": _fmt_conc(frac)}
                                    for el, frac in lay.composition.items() if frac > 0],
                    "thickness_um": (_fmt_conc(lay.thickness_um) if lay.thickness_um > 0
                                     else "基底(半无限)"),
                    "is_substrate": (i == n - 1 and lay.thickness_um <= 0),
                }
                for i, lay in enumerate(ls)
            ],
        }
    is_ml = structure_ctx is not None

    summary = {
        "n_elements": len(assignments),
        "n_quant": len(quant),
        "n_peaks": len(report.peaks),
        "n_artifacts": len(artifact_peaks),
        "quant_sum": "多层" if is_ml else _fmt_conc(sum(q.concentration for q in report.quant)),
        "tier": report.quant[0].tier.value if report.quant else "",
        "tier_label": _label(report.quant[0].tier) if report.quant else "",
    }

    return {
        "sample": sample,
        "spectrum": sp_meta,
        "plot_b64": _img_b64(report.plot_path),
        "assignments": assignments,
        "quant": quant,
        "qc": qc,
        "artifact_peaks": artifact_peaks,
        "structure": structure_ctx,
        "summary": summary,
        "interpretation": (report.interpretation.model_dump()
                           if report.interpretation else None),
    }


__all__ = ["build"]
