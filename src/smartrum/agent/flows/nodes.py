"""PocketFlow 节点：9 个，prep/exec/post + 条件路由 + 半成功契约（U#8）。

普通节点（Load/Baseline/Detect/Quant/QC/Render/Report）：直接调 core 确定性函数，无 LLM。
决策节点（ImageCalib/Assign）：内部跑 react.run_react，LLM 调工具决策。
post 返回 action 字符串做条件路由；DAG 顺序即 SOP，LLM 无权改顺序。

注：PocketFlow 0.0.3 用 prep/exec/post（非 action）。exec 返回值传给 post 作 exec_res。
"""

from __future__ import annotations

import json
import time
from typing import Any, Optional

from pocketflow import Node

from smartrum.agent.prompts import ANOMALY_PROMPT, ASSIGN_PROMPT, IMAGE_CALIB_PROMPT, INTERPRET_PROMPT
from smartrum.agent.react import run_react
from smartrum.agent.state import NodeMeta, SharedState
from smartrum.agent.tools import make_tool_map
from smartrum.core import elements as E
from smartrum.core.baseline import estimate_baseline, net_spectrum
from smartrum.core.fp import invert, invert_multilayer
from smartrum.core.peaks import detect_peaks
from smartrum.core.plotting import render_spectrum
from smartrum.core.qc import compute_qc
from smartrum.core.quant import quantify
from smartrum.io.tabular import load_tabular
from smartrum.models import (
    AnalysisReport,
    AnomalyReport,
    ConcentrationForm,
    Confidence,
    DetectorType,
    ElementAssignment,
    InstrumentParams,
    Interpretation,
    LodBasis,
    Peak,
    QuantResult,
    QuantTier,
    SampleInfo,
)


def _cfg(state: SharedState):
    """从 state 取配置枚举。"""
    return (
        DetectorType(state.detector),
        ConcentrationForm(state.quant_form),
        LodBasis(state.lod_basis),
    )


# --------------------------------------------------------------------------- #
# 1. LoadNode
# --------------------------------------------------------------------------- #
class LoadNode(Node):
    def prep(self, shared: dict) -> SharedState:
        return shared["state"]

    def exec(self, state: SharedState) -> dict:
        # 图像来源：UI 已用标定数字化（绕过文件读取），直接采用并保留 source=image /
        # intensity_unreliable（U#6）。消费后置空，避免 state.json 重复序列化大数组。
        if state.preloaded_spectrum is not None:
            sp = state.preloaded_spectrum
            state.spectrum = sp
            state.sample_id = sp.sample_id or state.sample_id or (
                state.input_paths[0] if state.input_paths else "")
            state.preloaded_spectrum = None
            return {"ok": True, "source": sp.source.value}
        if not state.input_paths:
            return {"ok": False, "error": "无 input_paths"}
        path = state.input_paths[0]
        # 一期：表格来源。图像来源由 ImageCalib 节点处理标定后 load_image。
        suf = path.lower().rsplit(".", 1)[-1]
        if suf in {"xlsx", "xls", "csv"}:
            sp = load_tabular(path)
            state.spectrum = sp
            state.sample_id = sp.sample_id or state.sample_id or path
            return {"ok": True, "source": "tabular"}
        return {"ok": False, "error": f"图像来源 {path} 需 ImageCalib 节点", "needs_calib": True}

    def post(self, shared: dict, prep_res: SharedState, exec_res: dict) -> str:
        state: SharedState = prep_res
        t0 = time.time()
        ok = exec_res.get("ok", False)
        action = "needs_calib" if (not ok and exec_res.get("needs_calib")) else "default"
        state.add_meta(NodeMeta(
            name="Load", ok=ok, action=action,
            elapsed_s=round(time.time() - t0, 3),
            warnings=[] if ok else [exec_res.get("error", "load failed")],
        ))
        return action  # needs_calib → ImageCalib（一期图像路径，CLI 不支持，UI 处理）


# --------------------------------------------------------------------------- #
# 2. ImageCalibNode（仅图像来源激活）
# --------------------------------------------------------------------------- #
class ImageCalibNode(Node):
    """决策节点：LLM 判断图像标定是否可信。一期：图像来源一律 needs_calib（UI 处理）。"""

    def prep(self, shared: dict) -> SharedState:
        return shared["state"]

    def exec(self, state: SharedState) -> dict:
        # 决策节点：跑 ReAct（若有 LLM key）；否则确定性降级（来源感知）
        from smartrum.agent.state import get_settings as _gs
        sp = state.spectrum
        # 图像来源且 spectrum 已就绪 = UI 已手填标定数字化 → 标定阶段直通，
        # 不再让 LLM 判定（避免无谓 token 与误判 needs_calib）。
        if sp is not None and sp.source.value == "image":
            return {
                "result": {"needs_calib": False,
                           "reason": "图像已 UI 标定数字化，标定直通"},
                "warnings": [],
                "degraded": True,
            }
        if not _gs().llm_api_key:
            # 无 key：确定性降级——表格来源直通，图像来源需 UI 手填标定。
            if sp is not None:
                needs = False
                reason = "表格来源无需标定（确定性降级）"
            else:
                path = (state.input_paths or [""])[0].lower()
                is_image = path.endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))
                needs = is_image
                reason = "图像来源需 UI 手填标定" if is_image \
                    else "表格来源无需标定（确定性降级）"
            return {
                "result": {
                    "needs_calib": needs,
                    "reason": reason,
                },
                "warnings": (["图像来源需 UI 手填标定，CLI 终止此样品"] if needs else []),
                "degraded": True,
            }
        tm = make_tool_map(state)
        outcome = run_react(IMAGE_CALIB_PROMPT, tm, max_turns=4)
        return {"result": outcome.result, "warnings": outcome.warnings,
                "degraded": outcome.degraded, "n_turns": outcome.n_turns,
                "tokens": (outcome.tokens_in, outcome.tokens_out)}

    def post(self, shared: dict, prep_res: SharedState, exec_res: dict) -> str:
        state: SharedState = prep_res
        t0 = time.time()
        result = exec_res.get("result", {})
        warnings = exec_res.get("warnings", [])
        needs = result.get("needs_calib", True) if result else True
        if needs:
            warnings.append("图像来源需 UI 手填标定，CLI 终止此样品")
        action = "needs_calib" if needs else "default"
        tk = exec_res.get("tokens", (0, 0))
        state.add_meta(NodeMeta(
            name="ImageCalib", ok=not needs, action=action,
            elapsed_s=round(time.time() - t0, 3),
            tokens_in=int(tk[0]), tokens_out=int(tk[1]),
            n_turns=int(exec_res.get("n_turns", 0)),
            warnings=warnings,
        ))
        return action  # 一期 needs_calib 时无法继续（缺手填标定），返回让 Flow 结束


# --------------------------------------------------------------------------- #
# 3. BaselineNode
# --------------------------------------------------------------------------- #
class BaselineNode(Node):
    def prep(self, shared: dict) -> SharedState:
        return shared["state"]

    def exec(self, state: SharedState) -> dict:
        if state.spectrum is None:
            return {"ok": False, "error": "无 spectrum"}
        b = estimate_baseline(state.spectrum.counts_np)
        state.baseline = b.tolist()
        return {"ok": True, "median_ratio": float(
            __import__("numpy").median(b / __import__("numpy").clip(state.spectrum.counts_np, 1, None))
        )}

    def post(self, shared: dict, prep_res: SharedState, exec_res: dict) -> str:
        state: SharedState = prep_res
        ok = exec_res.get("ok", False)
        state.add_meta(NodeMeta(
            name="Baseline", ok=ok,
            warnings=[] if ok else [exec_res.get("error", "")],
        ))
        return "default"


# --------------------------------------------------------------------------- #
# 4. DetectPeaksNode
# --------------------------------------------------------------------------- #
class DetectPeaksNode(Node):
    def prep(self, shared: dict) -> SharedState:
        return shared["state"]

    def exec(self, state: SharedState) -> dict:
        if state.spectrum is None or state.baseline is None:
            return {"ok": False, "error": "缺 spectrum/baseline"}
        sp = state.spectrum
        peaks = detect_peaks(sp.energy_np, sp.counts_np, state.baseline_np)
        state.peaks = peaks
        return {"ok": True, "n_peaks": len(peaks)}

    def post(self, shared: dict, prep_res: SharedState, exec_res: dict) -> str:
        state: SharedState = prep_res
        ok = exec_res.get("ok", False)
        state.add_meta(NodeMeta(name="DetectPeaks", ok=ok,
                                warnings=[] if ok else [exec_res.get("error", "")]))
        return "default"


# --------------------------------------------------------------------------- #
# 5. AssignNode（决策节点：LLM 归属）
# --------------------------------------------------------------------------- #
class AssignNode(Node):
    def prep(self, shared: dict) -> SharedState:
        return shared["state"]

    def exec(self, state: SharedState) -> dict:
        from smartrum.agent.state import get_settings as _gs
        s = _gs()
        # 确定性归属始终权威（宪法 v2.1 原则 I）：U#3 假峰剔除 + 全局 offset 校准 + Kα/Kβ 自洽。
        # LLM 不做归属，避免概率性输出定结论 + 恢复 LLM 路径曾丢的假峰剔除。
        asgn, arts, off = E.assign_elements(
            state.peaks, energy_uncalibrated=state.spectrum.energy_uncalibrated
        )
        state.assignments = asgn
        state.artifact_peaks = arts
        state.energy_offset = off

        warnings: list[str] = []
        n_turns = 0
        tokens = (0, 0)
        degraded = False

        # LLM 仅提供 FP 反演初值（initial_guess）；仅 tier_c/auto + 有 key 时有消费者。
        # tier_a / 无 key：无需 initial_guess（FP 不跑），确定性归属即终态，非降级。
        if s.llm_api_key and s.quant_tier in ("tier_c", "auto"):
            tm = make_tool_map(state)
            outcome = run_react(ASSIGN_PROMPT, tm, max_turns=8)  # 收窄：只估 initial_guess
            n_turns = outcome.n_turns
            tokens = (outcome.tokens_in, outcome.tokens_out)
            if outcome.degraded:
                degraded = True
                warnings.extend(outcome.warnings)
                warnings.append("LLM 初值失败，FP 将用等权初值")
            else:
                ig = outcome.result.get("initial_guess") if isinstance(outcome.result, dict) else None
                if isinstance(ig, dict) and ig:
                    state.initial_guess = {str(k): float(v) for k, v in ig.items() if v}
                else:
                    degraded = True
                    warnings.append("LLM 未产出 initial_guess，FP 将用等权初值")

        return {
            "ok": True, "degraded": degraded,
            "n_assigned": sum(1 for a in asgn if a.element),
            "n_turns": n_turns, "tokens": tokens, "warnings": warnings,
        }

    def post(self, shared: dict, prep_res: SharedState, exec_res: dict) -> str:
        state: SharedState = prep_res
        ok = exec_res.get("ok", False)
        warnings = exec_res.get("warnings", [])
        # U#8 半成功：partial 归属留痕
        n_unassigned = sum(1 for a in state.assignments if a.confidence == Confidence.UNASSIGNED)
        if n_unassigned:
            warnings.append(f"{n_unassigned} 个峰未归属（U#8 partial）")
        tk = exec_res.get("tokens", (0, 0))
        state.add_meta(NodeMeta(
            name="Assign", ok=ok, action="default",
            tokens_in=int(tk[0]), tokens_out=int(tk[1]),
            n_turns=int(exec_res.get("n_turns", 0)),
            warnings=warnings,
        ))
        return "default"


# --------------------------------------------------------------------------- #
# 5.5 AnomalyDetectorNode（LLM 异常检测，阶段 9；FP 模式才跑）
# --------------------------------------------------------------------------- #
_SUSPICIOUS_ELEMENTS = {"Re", "W", "Sb", "Ge", "Bi", "Os", "Ir"}


def _anomaly_data(state: SharedState) -> dict:
    """异常检测用数据摘要：来源/SNR/基线比/元素/可疑元素/未归属。"""
    import numpy as _np
    sp = state.spectrum
    snrs = [p.snr for p in state.peaks] if state.peaks else []
    bl_ratio = None
    if state.baseline is not None and sp is not None:
        b = _np.asarray(state.baseline, float)
        c = _np.asarray(sp.counts, float)
        bl_ratio = round(float(_np.median(b) / max(_np.median(c), 1e-9)), 3)
    elements = sorted({a.element for a in state.assignments if a.element})
    return {
        "sample_id": state.sample_id,
        "source": sp.source.value if sp else None,
        "energy_uncalibrated": sp.energy_uncalibrated if sp else None,
        "intensity_unreliable": sp.intensity_unreliable if sp else None,
        "n_channels": sp.n_channels if sp else 0,
        "e_range": ([round(float(sp.energy_np[0]), 2), round(float(sp.energy_np[-1]), 2)]
                    if sp and len(sp.energy_kev) else None),
        "baseline_median_ratio": bl_ratio,
        "n_peaks": len(state.peaks),
        "max_snr": round(max(snrs), 1) if snrs else 0.0,
        "low_snr_peaks": sum(1 for s in snrs if s < 10),
        "elements": elements,
        "suspicious_elements": [e for e in elements if e in _SUSPICIOUS_ELEMENTS],
        "n_artifact_peaks": len(state.artifact_peaks),
        "n_unassigned": sum(1 for a in state.assignments
                            if a.confidence == Confidence.UNASSIGNED),
    }


class AnomalyDetectorNode(Node):
    """LLM 异常检测：摆放/噪声/衰减/可疑谱形（假金 Re/W/Sb/Ge/Bi 等）。

    仅 FP 模式（quant_tier∈{tier_c,auto}）+ 有 key 时跑；tier_a 默认跳过（不加 LLM 调用）。
    复用 run_react（空 tool_map + emit_result，数据内嵌 prompt，budget_exempt）。
    high/medium severity → meta 警告（默认不阻塞下游）。
    """

    def prep(self, shared: dict) -> SharedState:
        return shared["state"]

    def exec(self, state: SharedState) -> dict:
        from smartrum.agent.state import get_settings as _gs
        s = _gs()
        if s.quant_tier not in ("tier_c", "auto"):
            return {"ok": True, "degraded": False, "reason": "FP 模式未启用，跳过"}
        if not s.llm_api_key:
            return {"ok": True, "degraded": True, "reason": "无 API key，跳过异常检测"}
        data = json.dumps(_anomaly_data(state), ensure_ascii=False)
        prompt = ANOMALY_PROMPT.replace("__DATA__", data)
        outcome = run_react(prompt, {}, model=s.lite_model, max_turns=3, budget_exempt=True)
        tk = (outcome.tokens_in, outcome.tokens_out)
        if outcome.degraded:
            return {"ok": True, "degraded": True,
                    "reason": "LLM 降级：" + "; ".join(outcome.warnings), "tokens": tk}
        try:
            r = outcome.result or {}
            severity = str(r.get("severity", "low")).strip().lower() or "low"
            recommendation = str(r.get("recommendation", "continue")).strip().lower() or "continue"
            if severity not in ("low", "medium", "high"):
                severity = "low"
            if recommendation not in ("continue", "caution", "abort"):
                recommendation = "continue"
            rep = AnomalyReport(
                anomalies=[str(x) for x in (r.get("anomalies") or [])],
                severity=severity, recommendation=recommendation,
            )
            state.anomaly = rep
            return {"ok": True, "degraded": False, "severity": rep.severity,
                    "recommendation": rep.recommendation, "n_anomalies": len(rep.anomalies),
                    "tokens": tk, "n_turns": outcome.n_turns}
        except Exception as e:
            return {"ok": True, "degraded": True, "reason": f"解析失败: {e}", "tokens": tk}

    def post(self, shared: dict, prep_res: SharedState, exec_res: dict) -> str:
        state: SharedState = prep_res
        warnings: list[str] = []
        if exec_res.get("degraded"):
            if exec_res.get("reason") and "跳过" not in exec_res["reason"]:
                warnings.append(exec_res["reason"])
        elif exec_res.get("severity") in ("medium", "high"):
            warnings.append(f"异常检测 {exec_res['severity']}（{exec_res.get('recommendation','continue')}）："
                            f"{exec_res.get('n_anomalies', 0)} 条")
        tk = exec_res.get("tokens", (0, 0))
        state.add_meta(NodeMeta(
            name="Anomaly", ok=True, action="default",
            tokens_in=int(tk[0]), tokens_out=int(tk[1]),
            n_turns=int(exec_res.get("n_turns", 0)), warnings=warnings,
        ))
        return "default"


# --------------------------------------------------------------------------- #
# 5.6 FPInvertNode（决策路由：tier_c FP 物理反演 / tier_a 经验）
# --------------------------------------------------------------------------- #
def _measured_from_state(state: SharedState) -> tuple[dict, list[int]]:
    """从 state.peaks + state.assignments 构造 FP 反演输入。

    返回 ({(Z, line_macro): net_counts}, [Z...])；同元素同线取最大净计数。
    """
    peaks_by_idx = {p.index: p for p in state.peaks}
    measured: dict = {}
    z_list: list[int] = []
    for a in state.assignments:
        if not a.element:
            continue
        pk = peaks_by_idx.get(a.peak_idx)
        if pk is None or pk.net_counts <= 0:
            continue
        macro = E.line_name_to_macro(a.line)
        if macro is None:
            continue
        z = E.symbol_to_z(a.element)
        key = (z, macro)
        measured[key] = max(measured.get(key, 0.0), float(pk.net_counts))
        z_list.append(z)
    return measured, list(dict.fromkeys(z_list))


def _quant_from_bulk(struct: Structure) -> list[QuantResult]:
    """单层 bulk -> QuantResult 列表（tier_c）。"""
    comp = struct.layers[0].composition if struct.layers else {}
    return [QuantResult(element=el, concentration=frac,
                        form=ConcentrationForm.WT_PCT, tier=QuantTier.TIER_C,
                        detected=True, note="FP 物理反演")
            for el, frac in comp.items() if frac > 0]


def _quant_from_multilayer(struct: Structure) -> list[QuantResult]:
    """多层 -> 每层每元素一条 QuantResult（note 标层；基底厚度 0）。"""
    out: list[QuantResult] = []
    n = len(struct.layers)
    for j, lay in enumerate(struct.layers):
        label = "基底" if (j == n - 1 and lay.thickness_um <= 0) else f"层{j + 1}"
        for el, frac in lay.composition.items():
            if frac > 0:
                out.append(QuantResult(element=el, concentration=frac,
                                       form=ConcentrationForm.WT_PCT, tier=QuantTier.TIER_C,
                                       detected=True, note=f"FP 多层反演·{label}", layer_idx=j))
    return out


def _try_bulk_invert(measured, z_list, inst, initial_guess) -> Optional[Structure]:
    """单层 bulk 反演；失败/空成分返回 None。"""
    try:
        struct = invert(measured, z_list, inst, initial_guess=initial_guess)
        if not struct.layers or not struct.layers[0].composition:
            return None
        return struct
    except Exception:
        return None
_ML_RESIDUAL_THRESH = 0.5  # 多层反演最大相对残差超此 -> 病态降级（FR-004/SC-004）


def _ml_thickness_at_bounds(struct: Structure, eps: float = 0.02) -> bool:
    """任一非基底层厚度贴近 thickness_bounds 端点(0.01/50μm) -> 病态信号。"""
    n = len(struct.layers)
    for i, lay in enumerate(struct.layers):
        if i == n - 1 and lay.thickness_um <= 0:
            continue  # 基底半无限
        t = lay.thickness_um
        if abs(t - 0.01) < eps or abs(t - 50.0) < eps:
            return True
    return False


class FPInvertNode(Node):
    """FP 物理反演（Tier C）：peaks+assignments+仪器 → invert → quant(tier_c)+structure。

    quant_tier ∈ {tier_c, auto} 时跑 FP；失败或 tier_a → 降级路由到 QuantNode(tier_a)。
    post 返回 "tier_c"(→QC，跳过 Quant) 或 "tier_a"(→Quant)。
    """

    def prep(self, shared: dict) -> SharedState:
        return shared["state"]

    def exec(self, state: SharedState) -> dict:
        from smartrum.agent.state import get_settings as _gs
        s = _gs()
        if s.quant_tier not in ("tier_c", "auto"):
            return {"ok": True, "action": "tier_a", "degraded": False,
                    "reason": "quant_tier 非 tier_c/auto（预期跳过）"}
        measured, z_list = _measured_from_state(state)
        if not measured or not z_list:
            return {"ok": True, "action": "tier_a", "degraded": True,
                    "reason": "无可用归属/峰净计数"}
        inst = InstrumentParams(tube_kv=s.fp_tube_kv, anode=s.fp_anode,
                                incidence_deg=s.fp_incidence_deg, takeoff_deg=s.fp_takeoff_deg)

        dl = state.declared_layers
        if dl is not None and dl.n_layers > 1 and len(dl.layer_elements) == dl.n_layers:
            # 元素重叠（同元素在多层）-> 层间不可分，直接降级单层（spec Edge Cases）
            seen: set[str] = set()
            overlap = False
            for le in dl.layer_elements:
                for e in le:
                    if e in seen:
                        overlap = True
                        break
                    seen.add(e)
                if overlap:
                    break
            if overlap:
                struct = _try_bulk_invert(measured, z_list, inst, state.initial_guess)
                if struct is None:
                    return {"ok": True, "action": "tier_a", "degraded": True,
                            "reason": "元素重叠+单层失败"}
                state.quant = _quant_from_bulk(struct)
                state.structure = struct
                return {"ok": True, "action": "tier_c", "degraded": True,
                        "n": len(state.quant), "reason": "元素重叠层间不可分，降级单层",
                        "warnings": ["多层元素重叠，层间不可分，降级单层"]}
            # 多层 FP（Beer-Lambert）；失败降级单层 bulk
            try:
                struct, _nfev, max_resid, ok = invert_multilayer(
                    measured, dl.layer_elements, inst,
                    initial_guess=state.initial_guess, return_diag=True)
                if not struct.layers or not struct.layers[0].composition:
                    raise ValueError("invert_multilayer 返回空成分")
                if not ok or max_resid > _ML_RESIDUAL_THRESH or _ml_thickness_at_bounds(struct):
                    raise ValueError(f"多层病态(status_ok={ok} residual={max_resid:.2f})")
                state.quant = _quant_from_multilayer(struct)
                state.structure = struct
                return {"ok": True, "action": "tier_c", "degraded": False,
                        "n": len(state.quant), "multilayer": True}
            except Exception as e:
                struct = _try_bulk_invert(measured, z_list, inst, state.initial_guess)
                if struct is None:
                    return {"ok": True, "action": "tier_a", "degraded": True,
                            "reason": f"FP 失败(多层+单层): {e}"}
                state.quant = _quant_from_bulk(struct)
                state.structure = struct
                return {"ok": True, "action": "tier_c", "degraded": True,
                        "n": len(state.quant), "reason": f"多层降级单层: {e}",
                        "warnings": [f"多层 FP 失败，降级单层: {e}"]}

        # 单层 bulk 反演（现状）
        struct = _try_bulk_invert(measured, z_list, inst, state.initial_guess)
        if struct is None:
            return {"ok": True, "action": "tier_a", "degraded": True, "reason": "FP 失败: 单层反演异常"}
        state.quant = _quant_from_bulk(struct)
        state.structure = struct
        return {"ok": True, "action": "tier_c", "degraded": False, "n": len(state.quant)}

    def post(self, shared: dict, prep_res: SharedState, exec_res: dict) -> str:
        state: SharedState = prep_res
        action = exec_res.get("action", "tier_a")
        warnings: list[str] = list(exec_res.get("warnings", []))
        if action == "tier_a" and exec_res.get("degraded"):
            warnings.append(f"FP 降级 Tier A：{exec_res.get('reason', '未知')}")
        elif exec_res.get("degraded") and exec_res.get("reason"):
            warnings.append(exec_res["reason"])
        state.add_meta(NodeMeta(name="FPInvert", ok=True, action=action, warnings=warnings))
        return action


# --------------------------------------------------------------------------- #
# 6. QuantNode（条件路由：tierA/tierB）
# --------------------------------------------------------------------------- #
class QuantNode(Node):
    def prep(self, shared: dict) -> SharedState:
        return shared["state"]

    def exec(self, state: SharedState) -> dict:
        if not state.peaks:
            return {"ok": False, "error": "无 peaks"}
        detector, form, _ = _cfg(state)
        # Tier B（有标样）一期未接入；走 Tier A
        qr = quantify(
            state.assignments, state.peaks,
            detector=detector, form=form,
            intensity_unreliable=(state.spectrum.intensity_unreliable if state.spectrum else False),
        )
        state.quant = qr
        return {"ok": True, "tier": "tier_a", "n": len(qr),
                "sum": round(sum(q.concentration for q in qr), 2)}

    def post(self, shared: dict, prep_res: SharedState, exec_res: dict) -> str:
        state: SharedState = prep_res
        ok = exec_res.get("ok", False)
        warnings = exec_res.get("warnings", [])
        # U#8：定量 partial（缺灵敏度元素）
        if ok:
            n_partial = sum(1 for q in state.quant if not q.detected)
            if n_partial:
                warnings.append(f"{n_partial} 元素 <LOD 或无灵敏度（U#8 partial）")
        state.add_meta(NodeMeta(name="Quant", ok=ok, action=exec_res.get("tier", "tier_a"),
                                warnings=warnings))
        return "tier_a"  # 一期固定 Tier A


# --------------------------------------------------------------------------- #
# 7. QCNode
# --------------------------------------------------------------------------- #
class QCNode(Node):
    def prep(self, shared: dict) -> SharedState:
        return shared["state"]

    def exec(self, state: SharedState) -> dict:
        if state.spectrum is None or state.baseline is None:
            return {"ok": False, "error": "缺 spectrum/baseline"}
        detector, form, lod_basis = _cfg(state)
        qc = compute_qc(
            state.spectrum, state.baseline_np, state.peaks,
            state.assignments, state.quant,
            detector=detector, lod_basis=lod_basis, form=form,
        )
        state.qc = qc
        return {"ok": True, "overall_confidence": qc.overall_confidence}

    def post(self, shared: dict, prep_res: SharedState, exec_res: dict) -> str:
        state: SharedState = prep_res
        ok = exec_res.get("ok", False)
        state.add_meta(NodeMeta(name="QC", ok=ok,
                                warnings=[] if ok else [exec_res.get("error", "")]))
        return "default"


# --------------------------------------------------------------------------- #
# 8. RenderNode
# --------------------------------------------------------------------------- #
class RenderNode(Node):
    def prep(self, shared: dict) -> SharedState:
        return shared["state"]

    def exec(self, state: SharedState) -> dict:
        if state.spectrum is None:
            return {"ok": False, "error": "无 spectrum"}
        from smartrum.config import get_settings
        s = get_settings()
        out = s.output_dir / f"{state.sample_id or 'sample'}_agent_spectrum.png"
        p = render_spectrum(
            state.spectrum, baseline=state.baseline_np,
            peaks=state.peaks, assignments=state.assignments,
            out_path=out, energy_offset_applied=state.energy_offset,
        )
        state.plot_path = str(p)
        return {"ok": True, "path": str(p)}

    def post(self, shared: dict, prep_res: SharedState, exec_res: dict) -> str:
        state: SharedState = prep_res
        ok = exec_res.get("ok", False)
        state.add_meta(NodeMeta(name="Render", ok=ok,
                                warnings=[] if ok else [exec_res.get("error", "")]))
        return "default"


# --------------------------------------------------------------------------- #
# 9. ReportNode（校验前置齐全，组装 AnalysisReport）
# --------------------------------------------------------------------------- #
class ReportNode(Node):
    def prep(self, shared: dict) -> SharedState:
        return shared["state"]

    def exec(self, state: SharedState) -> dict:
        # 前置校验：缺则失败（SOP 防跳步）
        missing = []
        if state.spectrum is None: missing.append("spectrum")
        if state.baseline is None: missing.append("baseline")
        if not state.peaks: missing.append("peaks")
        if not state.assignments: missing.append("assignments")
        if not state.quant: missing.append("quant")
        if state.qc is None: missing.append("qc")
        if state.plot_path is None: missing.append("plot")
        if missing:
            return {"ok": False, "error": f"前置缺失: {missing}", "missing": missing}

        detector, form, _ = _cfg(state)
        report = AnalysisReport(
            sample=SampleInfo(
                sample_id=state.sample_id,
                source=state.spectrum.source,
                input_paths=state.input_paths,
                detector=detector,
                quant_form=form,
                notes=state.spectrum.notes,
            ),
            spectrum=state.spectrum,
            baseline=state.baseline,
            peaks=state.peaks,
            assignments=state.assignments,
            quant=state.quant,
            qc=state.qc,
            artifact_peaks=state.artifact_peaks,
            plot_path=state.plot_path,
            interpretation=state.interpretation,
            structure=state.structure,
        )
        state.report = report
        # 落盘 state.json（断点续跑 / 评测回放）
        from smartrum.config import get_settings
        s = get_settings()
        state.save(s.output_dir / f"{state.sample_id or 'sample'}_state.json")
        return {"ok": True}

    def post(self, shared: dict, prep_res: SharedState, exec_res: dict) -> str:
        state: SharedState = prep_res
        ok = exec_res.get("ok", False)
        state.add_meta(NodeMeta(name="Report", ok=ok,
                                warnings=[] if ok else [exec_res.get("error", "")]))
        return "default"


def _interpret_data(state: SharedState) -> dict:
    """把分析结果拍成紧凑 dict 供解读 prompt 内嵌（只读，禁造源头）。"""
    sp = state.spectrum
    qc = state.qc
    return {
        "sample_id": state.sample_id,
        "source": sp.source.value if sp else None,
        "energy_uncalibrated": sp.energy_uncalibrated if sp else None,
        "intensity_unreliable": sp.intensity_unreliable if sp else None,
        "n_peaks": len(state.peaks),
        "energy_offset": state.energy_offset,
        "n_unassigned": sum(1 for a in state.assignments
                            if a.confidence == Confidence.UNASSIGNED),
        "assignments": [
            {"element": a.element, "line": a.line,
             "theoretical_kev": round(a.theoretical_kev, 3),
             "delta_kev": round(a.delta_kev, 3),
             "confidence": a.confidence.value,
             "consistency_ok": a.consistency_ok, "note": a.note}
            for a in state.assignments if a.element
        ],
        "quant": [
            {"element": q.element, "concentration": round(q.concentration, 4),
             "form": q.form.value, "tier": q.tier.value,
             "detected": q.detected, "note": q.note}
            for q in state.quant
        ],
        "qc": ({
            "overall_confidence": round(qc.overall_confidence, 3),
            "calibration_note": qc.calibration_note,
            "elements": [
                {"element": e.element, "lod": round(e.lod, 5),
                 "confidence": round(e.confidence, 3),
                 "detected": e.detected, "note": e.note}
                for e in qc.elements
            ],
        } if qc else None),
        "artifact_peaks": [
            {"center_kev": round(p.center_kev, 3), "height": round(p.height, 1)}
            for p in state.artifact_peaks
        ],
    }


# --------------------------------------------------------------------------- #
# 10. InterpretNode（决策节点：LLM 数据解读，报告末尾段落）
# --------------------------------------------------------------------------- #
class InterpretNode(Node):
    """LLM 基于已确定结果产出 overview/findings/anomalies。

    无 key / 预算超限 / 解析失败 → interpretation=None + warning（节略去，不致流程失败）。
    复用 run_react（空 tool_map，仅 emit_result）：数据内嵌 prompt，LLM 一轮收口。
    """

    def prep(self, shared: dict) -> SharedState:
        return shared["state"]

    def exec(self, state: SharedState) -> dict:
        from smartrum.agent.state import get_settings as _gs
        s = _gs()
        if not s.llm_api_key:
            return {"ok": True, "degraded": True, "reason": "无 API key，跳过 LLM 解读"}

        data = json.dumps(_interpret_data(state), ensure_ascii=False)
        prompt = INTERPRET_PROMPT.replace("__DATA__", data)
        outcome = run_react(prompt, {}, model=s.lite_model, max_turns=3,
                            budget_exempt=True)
        tk = (outcome.tokens_in, outcome.tokens_out)
        if outcome.degraded:
            reason = "LLM 降级：" + "; ".join(outcome.warnings) if outcome.warnings else "ReAct 未收口"
            return {"ok": True, "degraded": True, "reason": reason, "tokens": tk}
        try:
            r = outcome.result or {}
            if not isinstance(r, dict):
                r = {"overview": str(r)}
            interp = Interpretation(
                overview=str(r.get("overview") or r.get("summary") or "").strip(),
                findings=[str(x) for x in (r.get("findings") or r.get("key_findings") or [])],
                anomalies=[str(x) for x in (r.get("anomalies") or r.get("caveats") or [])],
            )
            if not interp.overview and not interp.findings:
                raw = json.dumps(r, ensure_ascii=False)[:200]
                raise ValueError(f"LLM 未产出 overview/findings（原始: {raw}）")
            state.interpretation = interp
            return {"ok": True, "degraded": False, "tokens": tk, "n_turns": outcome.n_turns}
        except Exception as e:
            return {"ok": True, "degraded": True,
                    "reason": f"LLM 结论解析失败: {e}", "tokens": tk}

    def post(self, shared: dict, prep_res: SharedState, exec_res: dict) -> str:
        state: SharedState = prep_res
        warnings: list[str] = []
        if exec_res.get("degraded"):
            warnings.append(exec_res.get("reason", "Interpret 降级"))
        tk = exec_res.get("tokens", (0, 0))
        state.add_meta(NodeMeta(
            name="Interpret", ok=True, action="default",
            tokens_in=int(tk[0]), tokens_out=int(tk[1]),
            n_turns=int(exec_res.get("n_turns", 0)),
            warnings=warnings,
        ))
        return "default"


__all__ = [
    "AnomalyDetectorNode",
    "AssignNode",
    "BaselineNode",
    "DetectPeaksNode",
    "FPInvertNode",
    "ImageCalibNode",
    "InterpretNode",
    "LoadNode",
    "QCNode",
    "QuantNode",
    "RenderNode",
    "ReportNode",
]
