"""流组装：Load>>ImageCalib>>Baseline>>Detect>>Assign>>Quant>>QC>>Render>>Report。

DAG 顺序即 SOP，LLM 无权改。条件路由：Load/ImageCalib 对图像来源跳 needs_calib。
BatchFlow 隔离（U#9）：每样品独立 SharedState 实例。
"""

from __future__ import annotations

from pocketflow import Flow

from smartrum.agent.flows.nodes import (
    AssignNode,
    BaselineNode,
    DetectPeaksNode,
    ImageCalibNode,
    LoadNode,
    QCNode,
    QuantNode,
    RenderNode,
    ReportNode,
)
from smartrum.agent.state import SharedState


def build_flow() -> Flow:
    """组装单样品分析流。"""
    load = LoadNode()
    calib = ImageCalibNode()
    base = BaselineNode()
    detect = DetectPeaksNode()
    assign = AssignNode()
    quant = QuantNode()
    qc = QCNode()
    render = RenderNode()
    report = ReportNode()

    # 主线 default
    load >> calib
    # 图像来源：Load 判 needs_calib → 仍交给 ImageCalib 决策（→ needs_calib 回退 UI）
    load - "needs_calib" >> calib
    calib >> base
    base >> detect
    detect >> assign
    assign >> quant
    # Quant 返回 "tier_a"（一期固定）
    quant - "tier_a" >> qc
    qc >> render
    render >> report

    flow = Flow(start=load)
    return flow


def run_one(
    input_paths: list[str] | str,
    *,
    sample_id: str | None = None,
    detector: str = "sdd",
    quant_form: str = "wt%",
    lod_basis: str = "peak_channel",
) -> SharedState:
    """跑单个样品分析，返回 SharedState。"""
    if isinstance(input_paths, str):
        input_paths = [input_paths]
    state = SharedState(
        sample_id=sample_id or "",
        input_paths=list(input_paths),
        detector=detector,
        quant_form=quant_form,
        lod_basis=lod_basis,
    )
    shared = state.to_shared_dict()
    flow = build_flow()
    flow.run(shared)
    return shared["state"]


def run_batch(items: list[dict]) -> list[SharedState]:
    """批量多样品。每样品独立 SharedState（U#9 隔离）。

    Args:
        items: list of {input_paths, sample_id?, detector?, quant_form?, lod_basis?}
    """
    results = []
    for it in items:
        results.append(run_one(
            it["input_paths"],
            sample_id=it.get("sample_id"),
            detector=it.get("detector", "sdd"),
            quant_form=it.get("quant_form", "wt%"),
            lod_basis=it.get("lod_basis", "peak_channel"),
        ))
    return results


__all__ = ["build_flow", "run_batch", "run_one"]
