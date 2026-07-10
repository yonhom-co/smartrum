"""流组装：Load>>ImageCalib>>Baseline>>Detect>>Assign>>Anomaly>>FPInvert>>Quant>>QC>>Render>>Interpret>>Report。

DAG 顺序即 SOP，LLM 无权改。条件路由：Load/ImageCalib 对图像来源跳 needs_calib。
BatchFlow 隔离（U#9）：每样品独立 SharedState 实例。
"""

from __future__ import annotations

from typing import Callable, Optional

from pocketflow import Flow

from smartrum.agent.flows.nodes import (
    AnomalyDetectorNode,
    AssignNode,
    BaselineNode,
    DetectPeaksNode,
    FPInvertNode,
    ImageCalibNode,
    InterpretNode,
    LoadNode,
    QCNode,
    QuantNode,
    RenderNode,
    ReportNode,
)
from smartrum.agent.react import ReactCtx, set_react_ctx
from smartrum.agent.state import SharedState
from smartrum.models import LayerSpec, Spectrum


def build_flow() -> Flow:
    """组装单样品分析流。"""
    load = LoadNode()
    calib = ImageCalibNode()
    base = BaselineNode()
    detect = DetectPeaksNode()
    assign = AssignNode()
    anomaly = AnomalyDetectorNode()
    fpinvert = FPInvertNode()
    quant = QuantNode()
    qc = QCNode()
    render = RenderNode()
    interpret = InterpretNode()
    report = ReportNode()

    # 主线 default
    load >> calib
    # 图像来源：Load 判 needs_calib → 仍交给 ImageCalib 决策（→ needs_calib 回退 UI）
    load - "needs_calib" >> calib
    calib >> base
    base >> detect
    detect >> assign
    # LLM 异常检测（FP 模式才跑，阶段 9）→ FP 物理反演
    assign >> anomaly
    anomaly >> fpinvert
    # FP 物理反演（Tier C）路由：tier_c 成功直跳 QC；tier_a/失败/跳过 → 经验 Quant
    fpinvert - "tier_c" >> qc
    fpinvert - "tier_a" >> quant
    # Quant 返回 "tier_a"（一期固定）
    quant - "tier_a" >> qc
    qc >> render
    # LLM 数据解读（报告末尾段落）；无 key/超预算则降级省略，不阻塞 Report
    render >> interpret
    interpret >> report

    flow = Flow(start=load)
    return flow


def run_one(
    input_paths: list[str] | str,
    *,
    sample_id: str | None = None,
    detector: str = "sdd",
    quant_form: str = "wt%",
    lod_basis: str = "peak_channel",
    preloaded_spectrum: Optional[Spectrum] = None,
    on_event: Optional[Callable[[str, dict], None]] = None,
    budget_tokens: Optional[int] = None,
    declared_layers: Optional[LayerSpec] = None,
) -> SharedState:
    """跑单个样品分析，返回 SharedState。

    preloaded_spectrum：图像来源时，UI 已用标定数字化好的 Spectrum（绕过 LoadNode 读文件，
    保留 source=image / intensity_unreliable）。表格来源传 None。
    on_event：决策节点 ReAct 每步事件回调（text/tool_use/tool_result），供 UI 流式展示思考轨迹。
    budget_tokens：会话级 token 上限（U#12），None=不限；超限则 LLM 调用中止并降级为确定性归属。
    """
    if isinstance(input_paths, str):
        input_paths = [input_paths]
    state = SharedState(
        sample_id=sample_id or "",
        input_paths=list(input_paths),
        detector=detector,
        quant_form=quant_form,
        lod_basis=lod_basis,
        preloaded_spectrum=preloaded_spectrum,
        declared_layers=declared_layers,
    )
    shared = state.to_shared_dict()
    flow = build_flow()
    # 阶段 5：把 on_event + token 预算装进 contextvar，供 run_react 读取（跨节点累积）。
    needs_ctx = on_event is not None or budget_tokens is not None
    if needs_ctx:
        set_react_ctx(ReactCtx(on_event=on_event, budget_tokens=budget_tokens))
        try:
            flow.run(shared)
        finally:
            set_react_ctx(None)  # 清理，避免同线程下一次分析串台
    else:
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
