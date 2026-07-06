"""Agent 工具封装（Claude-Code 式）。

工具 = Anthropic tool schema + Python handler。只服务决策节点（ImageCalib/Assign）的 ReAct。
约束（上下文卫生）：
- 只回结构化摘要（紧凑 dict/JSON），绝不回原始 ndarray
- 大对象常驻 SharedState，工具回执引用 + 摘要
- handler 异常一律 return {ok:false, error}，不抛——让 LLM 自修正
- 入参用 dict 校验
"""

from __future__ import annotations

from typing import Any, Callable

from smartrum.agent.state import SharedState
from smartrum.core import elements as E


def _ok(**kw) -> dict[str, Any]:
    return {"ok": True, **kw}


def _err(msg: str, **kw) -> dict[str, Any]:
    return {"ok": False, "error": msg, **kw}


# --------------------------------------------------------------------------- #
# 工具实现
# --------------------------------------------------------------------------- #
def tool_inspect_spectrum(state: SharedState) -> dict[str, Any]:
    """谱摘要：通道数、能量范围、主峰位置列表、来源标记。"""
    sp = state.spectrum
    if sp is None:
        return _err("spectrum 未加载")
    e = sp.energy_np
    c = sp.counts_np
    # 取净高 top8 峰位置（粗，不含拟合）
    base = state.baseline_np
    net = (c - base) if base is not None else c
    net = __import__("numpy").clip(net, 0, None)
    idx = __import__("numpy").argsort(net)[-8:][::-1]
    top = [
        {"kev": round(float(e[i]), 3), "net": round(float(net[i]), 1)}
        for i in idx
        if net[i] > 0
    ]
    return _ok(
        sample_id=sp.sample_id,
        n_channels=sp.n_channels,
        e_min=round(float(e[0]), 3),
        e_max=round(float(e[-1]), 3),
        source=sp.source.value,
        energy_uncalibrated=sp.energy_uncalibrated,
        intensity_unreliable=sp.intensity_unreliable,
        top_peaks=top,
    )


def tool_query_lines(
    state: SharedState, emin: float, emax: float, series: str = "K"
) -> dict[str, Any]:
    """查 [emin,emax] 内候选谱线。series ∈ {K,L,both}。state 仅用于潜在扩展。"""
    _ = state  # 保留参数以匹配统一签名
    prefer = ("K",) if series == "K" else ("L",) if series == "L" else ("K", "L")
    rows = E.candidate_lines(emin, emax, prefer_series=prefer)
    compact = [
        {"el": r["symbol"], "line": r["line"], "kev": r["kev"], "prob": r["prob"]}
        for r in rows
    ]
    return _ok(count=len(compact), lines=compact)


def tool_check_consistency(
    state: SharedState, peak_kev: float, element: str, line: str
) -> dict[str, Any]:
    """检查某峰归属某元素某线后，伴线（Kβ/Lβ）是否在峰列表中且强度比合理。"""
    if not state.peaks:
        return _err("peaks 未就绪")

    z = E.symbol_to_z(element)
    series = "K" if line.startswith("K") else "L"
    comp = E._companion_line(z, series)
    if comp is None:
        return _ok(has_companion_formula=False, note="无伴线公式，不惩罚")
    comp_name, comp_kev, ratio_theory = comp
    # 在峰列表找伴线（容差随 offset 放宽；未标定能量时再 ×2）
    uncalib = state.spectrum is not None and state.spectrum.energy_uncalibrated
    tol = 0.15 * (2.0 if uncalib else 1.0)
    peaks_by_e = sorted(state.peaks, key=lambda p: p.center_kev)
    nearby = [p for p in peaks_by_e if abs(p.center_kev - comp_kev) <= tol * 1.8]
    if not nearby:
        return _ok(has_companion_formula=True, companion=comp_name,
                   companion_kev=round(comp_kev, 3), observed=False,
                   note=f"{comp_name} 未检出(可能<LOD)，不惩罚")
    comp_pk = min(nearby, key=lambda p: abs(p.center_kev - comp_kev))
    # 找主峰本身
    main = min(peaks_by_e, key=lambda p: abs(p.center_kev - (peak_kev - state.energy_offset)))
    ratio_obs = comp_pk.height / main.height if main.height > 0 else 0.0
    lo, hi = ratio_theory * 0.4, ratio_theory * 1.6
    ok = lo <= ratio_obs <= hi
    return _ok(
        has_companion_formula=True,
        companion=comp_name,
        companion_kev=round(comp_kev, 3),
        observed=True,
        ratio_obs=round(float(ratio_obs), 3),
        ratio_theory=round(float(ratio_theory), 3),
        consistent=bool(ok),
    )


def tool_inspect_image_calibration(state: SharedState) -> dict[str, Any]:
    """图像来源：返回标定状态（是否 needs_calib）。"""
    sp = state.spectrum
    if sp is None:
        return _err("spectrum 未加载")
    if sp.source.value != "image":
        return _ok(source="tabular", needs_calib=False)
    return _ok(
        source="image",
        needs_calib=True,
        intensity_unreliable=sp.intensity_unreliable,
        note="图像来源需 UI 手填标定（OCR 一期不可靠）",
    )


def tool_read_state(state: SharedState, key: str) -> dict[str, Any]:
    """受控读 shared 字段。"""
    allowed = {
        "energy_offset", "peaks_summary", "assignments_summary",
        "quant_summary", "qc_summary",
    }
    if key not in allowed:
        return _err(f"不可读 key={key}，允许: {sorted(allowed)}")
    if key == "energy_offset":
        return _ok(value=state.energy_offset)
    if key == "peaks_summary":
        return _ok(count=len(state.peaks),
                   peaks=[{"kev": round(p.center_kev, 3), "snr": round(p.snr, 2)}
                          for p in state.peaks[:20]])
    if key == "assignments_summary":
        return _ok(assignments=[{"el": a.element, "line": a.line,
                                 "kev": a.theoretical_kev, "conf": a.confidence.value}
                                for a in state.assignments if a.element])
    if key == "quant_summary":
        return _ok(quant=[{"el": q.element, "conc": q.concentration, "form": q.form.value}
                          for q in state.quant])
    if key == "qc_summary":
        qc = state.qc
        return _ok(overall_confidence=qc.overall_confidence if qc else None)
    return _err("unreachable")


def tool_write_state(state: SharedState, key: str, value: Any) -> dict[str, Any]:
    """受控写 shared 字段（白名单）。LLM 用它提交归属结论。"""
    if key not in SharedState.model_fields:
        return _err(f"不可写 key={key}")
    # 只允许写白名单子集
    writable = {"energy_offset", "assignments", "quant"}
    if key not in writable:
        return _err(f"key={key} 不在可写白名单 {sorted(writable)}")
    try:
        setattr(state, key, value)
    except Exception as e:
        return _err(f"写入失败: {e}")
    return _ok(key=key)


# --------------------------------------------------------------------------- #
# 工具注册表 + Anthropic schema
# --------------------------------------------------------------------------- #
ToolHandler = Callable[..., dict[str, Any]]


def _schema(name: str, desc: str, props: dict, required: list[str]) -> dict:
    return {
        "name": name,
        "description": desc,
        "input_schema": {
            "type": "object",
            "properties": props,
            "required": required,
        },
    }


SCHEMA_INSPECT_SPECTRUM = _schema(
    "inspect_spectrum",
    "查看当前光谱摘要：通道数、能量范围、主峰位置列表、来源标记。无需参数。",
    {},
    [],
)
SCHEMA_QUERY_LINES = _schema(
    "query_lines",
    "查询给定能量区间 [emin,emax] 内的候选 XRF 谱线（K/L 系）。",
    {
        "emin": {"type": "number", "description": "起始能量 keV"},
        "emax": {"type": "number", "description": "结束能量 keV"},
        "series": {"type": "string", "enum": ["K", "L", "both"], "description": "谱线系，默认 K"},
    },
    ["emin", "emax"],
)
SCHEMA_CHECK_CONSISTENCY = _schema(
    "check_consistency",
    "检查某峰归属某元素某线后，伴线(Kβ/Lβ)是否在峰列表中且强度比合理（自洽校验）。",
    {
        "peak_kev": {"type": "number", "description": "待归属峰的实测能量 keV"},
        "element": {"type": "string", "description": "元素符号如 Fe"},
        "line": {"type": "string", "description": "谱线如 Ka1/Kb1/La1"},
    },
    ["peak_kev", "element", "line"],
)
SCHEMA_INSPECT_IMAGE_CALIBRATION = _schema(
    "inspect_image_calibration",
    "检查图像来源是否需要手填标定。无需参数。",
    {},
    [],
)
SCHEMA_READ_STATE = _schema(
    "read_state",
    "受控读取 shared 状态摘要。",
    {
        "key": {"type": "string",
                "enum": ["energy_offset", "peaks_summary", "assignments_summary",
                         "quant_summary", "qc_summary"]},
    },
    ["key"],
)
SCHEMA_WRITE_STATE = _schema(
    "write_state",
    "受控写入 shared 状态（仅 energy_offset/assignments/quant 可写）。",
    {
        "key": {"type": "string", "enum": ["energy_offset", "assignments", "quant"]},
        "value": {"description": "写入值"},
    },
    ["key", "value"],
)


def make_tool_map(state: SharedState) -> dict[str, tuple[dict, ToolHandler]]:
    """返回 {tool_name: (schema, handler)}，handler 已绑定 state。"""
    return {
        "inspect_spectrum": (SCHEMA_INSPECT_SPECTRUM, lambda **kw: tool_inspect_spectrum(state)),
        "query_lines": (SCHEMA_QUERY_LINES, lambda **kw: tool_query_lines(state, **kw)),
        "check_consistency": (SCHEMA_CHECK_CONSISTENCY, lambda **kw: tool_check_consistency(state, **kw)),
        "inspect_image_calibration": (SCHEMA_INSPECT_IMAGE_CALIBRATION,
                                      lambda **kw: tool_inspect_image_calibration(state)),
        "read_state": (SCHEMA_READ_STATE, lambda **kw: tool_read_state(state, **kw)),
        "write_state": (SCHEMA_WRITE_STATE, lambda **kw: tool_write_state(state, **kw)),
    }


def execute_tool(tool_map: dict[str, tuple[dict, ToolHandler]],
                 name: str, args: dict) -> dict[str, Any]:
    """执行工具，异常一律回 {ok:false}（不抛，让 LLM 自修正）。"""
    if name not in tool_map:
        return _err(f"未知工具: {name}")
    _, handler = tool_map[name]
    try:
        return handler(**(args or {}))
    except Exception as e:
        return _err(f"{name} 执行失败: {e}")


__all__ = [
    "SCHEMA_CHECK_CONSISTENCY",
    "SCHEMA_INSPECT_IMAGE_CALIBRATION",
    "SCHEMA_INSPECT_SPECTRUM",
    "SCHEMA_QUERY_LINES",
    "SCHEMA_READ_STATE",
    "SCHEMA_WRITE_STATE",
    "execute_tool",
    "make_tool_map",
]
