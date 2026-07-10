"""Agent 评测（阶段 6.3）。

跑 N 次分析，断言每次都按 SOP 完成全部步骤、不跳过 QC、最终 report 字段齐全；
记录平均迭代轮数与 token 消耗，写入 outputs/eval.json。

- 有 LLM key：真实 ReAct，n_turns/token 有意义（成本可观测）。
- 无 key：确定性降级，n_turns/token=0，仍校验 SOP/报告完整性（可离线复现）。
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any, Optional

from smartrum.agent.flows.pipeline import run_one
from smartrum.agent.state import get_settings
from smartrum.config import estimate_cost_yuan

# SOP 有两个合法变体：tier_a（FP 未跑 -> 经验 Quant）与 tier_c（FP 成功直跳 QC，跳过 Quant）。
_SOP_FULL = ["Load", "ImageCalib", "Baseline", "DetectPeaks", "Assign", "Anomaly",
             "FPInvert", "Quant", "QC", "Render", "Interpret", "Report"]
_SOP_FP = ["Load", "ImageCalib", "Baseline", "DetectPeaks", "Assign", "Anomaly",
           "FPInvert", "QC", "Render", "Interpret", "Report"]
_VALID_SOPS = (_SOP_FULL, _SOP_FP)


def _report_complete(report) -> bool:
    """report 字段齐全（PRD：样品/光谱/峰/归属/定量/质控/图）。"""
    if report is None:
        return False
    return all([
        report.sample is not None,
        report.spectrum is not None,
        len(report.peaks) > 0,
        len(report.assignments) > 0,
        len(report.quant) > 0,
        report.qc is not None and len(report.qc.elements) > 0,
        bool(report.plot_path),
    ])


def _summarize_run(state) -> dict[str, Any]:
    names = [m.name for m in state.meta]
    return {
        "sample_id": state.sample_id,
        "sop_complete": names in _VALID_SOPS,
        "all_nodes_ok": all(m.ok for m in state.meta),
        "no_qc_skip": "QC" in names and next(m for m in state.meta if m.name == "QC").ok,
        "n_turns": sum(m.n_turns for m in state.meta),
        "tokens_in": sum(m.tokens_in for m in state.meta),
        "tokens_out": sum(m.tokens_out for m in state.meta),
        "n_elements": sum(1 for a in state.assignments if a.element),
        "quant_sum": round(sum(q.concentration for q in state.quant), 2),
        "overall_confidence": round(state.qc.overall_confidence, 3) if state.qc else 0.0,
        "report_complete": _report_complete(state.report),
        "qc_present": state.qc is not None and len(state.qc.elements) > 0,
        "elapsed_s": round(sum(m.elapsed_s for m in state.meta), 3),
    }


def run_eval(
    n: int = 5,
    input_path: Optional[str] = None,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """跑 N 次分析，汇总 SOP/报告/token 指标，写 eval.json，返回汇总 dict。

    Args:
        n: 跑几次。
        input_path: 分析输入；默认回归样本 xlsx。
        out_path: eval.json 输出路径；默认 outputs/eval.json。
    """
    s = get_settings()
    input_path = input_path or str(s.samples_dir / "XRF光谱数据.xlsx")
    runs: list[dict] = []
    for i in range(n):
        t0 = time.perf_counter()
        state = run_one([input_path], sample_id=f"eval-{i}")
        wall = time.perf_counter() - t0
        rec = _summarize_run(state)
        rec["wall_s"] = round(wall, 3)
        runs.append(rec)

    total_in = sum(r["tokens_in"] for r in runs)
    total_out = sum(r["tokens_out"] for r in runs)
    summary = {
        "n": n,
        "input": input_path,
        "llm_mode": bool(s.llm_api_key),
        "model": s.main_model,
        "avg_n_turns": round(statistics.fmean(r["n_turns"] for r in runs), 3) if n else 0,
        "avg_tokens_in": round(total_in / n) if n else 0,
        "avg_tokens_out": round(total_out / n) if n else 0,
        "total_tokens": total_in + total_out,
        "estimated_cost_yuan": round(estimate_cost_yuan(total_in, total_out, s), 4),
        "avg_wall_s": round(statistics.fmean(r["wall_s"] for r in runs), 3) if n else 0,
        "all_sop_complete": all(r["sop_complete"] for r in runs),
        "all_report_complete": all(r["report_complete"] for r in runs),
        "no_qc_skipped": all(r["no_qc_skip"] for r in runs),
        "runs": runs,
    }

    if out_path is None:
        out_path = s.output_dir / "eval.json"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["eval_path"] = str(out_path)
    return summary


__all__ = ["run_eval"]
