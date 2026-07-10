"""Streamlit 应用：上传 → 分析 → 一键导出 PDF（阶段 5）。

严格对齐 开发计划.md §5：
- 5.1 页面流：上传 / 样品信息表单（含量形态+探测器，U#4/U#7）/ 图像标定回退（U#5）/ 运行+流式思考轨迹 /
  结果预览（光谱图+定性表+定量表+QC表）/ 模板选择 + 一键导出 PDF。
- 5.2 会话与持久化：st.session_state 持有结果避免重跑；报告产物写 outputs/<timestamp>/。
- U#12 用量与成本治理：UI 鉴权门 + 会话级 token 预算上限（超限中止 LLM 并降级）+ 成本透明展示。

运行：uv run streamlit run src/smartrum/app/streamlit_app.py
可选鉴权：export SMARTRUM_UI_PASSWORD=xxx
"""

from __future__ import annotations

import html
import math
import queue
import tempfile
import threading
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional

import streamlit as st

from smartrum.agent.flows.pipeline import run_one
from smartrum.config import estimate_cost_yuan, get_settings
from smartrum.io.image import Calibration, CalibrationNeeded, load_image
from smartrum.models import Spectrum
from smartrum.report.context import build as build_report_context
from smartrum.report.render import available_templates, render_pdf

# --------------------------------------------------------------------------- #
# 常量与选项映射
# --------------------------------------------------------------------------- #
_TABULAR_EXTS = (".xlsx", ".xls", ".csv")
_IMAGE_EXTS = (".png", ".jpg", ".jpeg")

_QUANT_FORMS = {
    "wt%": "重量百分比 wt%",
    "at%": "原子百分比 at%",
    "ppm": "ppm",
    "oxide_wt%": "氧化物 wt%",
}
_DETECTORS = {"sdd": "硅漂移 SDD", "si_pin": "Si-PIN"}
_LOD_BASIS = {"peak_channel": "峰中心道", "fwhm_window": "峰 ± FWHM 窗"}

# 尝试导入点击取坐标组件；不可用时回退手填数值（保证 UI 永不因缺组件不可用）
try:
    from streamlit_image_coordinates import streamlit_image_coordinates as _img_coords  # type: ignore
    _HAS_IMG_COORDS = True
except Exception:  # pragma: no cover - 依赖缺失时的回退路径
    _img_coords = None  # type: ignore
    _HAS_IMG_COORDS = False


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(
        page_title="XRF 光谱分析系统", page_icon="🔬", layout="wide",
    )
    _apply_css()
    st.title("大模型驱动 XRF 光谱分析系统")
    st.caption("PocketFlow DAG 编排 + 节点内 ReAct · 从数据到 PDF 报告全流程自主")

    if not _auth_gate():
        return

    _render_sidebar()

    # 会话状态初始化
    ss = st.session_state
    ss.setdefault("analysis_state", None)
    ss.setdefault("analysis_error", None)
    ss.setdefault("image_spectrum", None)
    ss.setdefault("run_id", 0)

    files = st.file_uploader(
        "上传光谱数据（xlsx/xls/csv）或光谱图（png/jpg），可多选",
        type=list(_TABULAR_EXTS + _IMAGE_EXTS),
        accept_multiple_files=True,
        key="uploader",
    )

    if not files:
        st.info("👆 请上传文件开始分析。回归样本：`data/samples/XRF光谱数据.xlsx`。")
        _render_results_if_any()
        return

    primary, kind = _pick_primary(files)
    st.session_state["primary_path"] = str(primary)
    st.caption(f"**将分析**：`{primary.name}`（{'表格' if kind == 'tabular' else '图像'}来源）")

    sample_id, notes, quant_form, detector, lod_basis = _sample_form()

    # 多层结构（可选，阶段 10）：格式 "Au|Cu" / "Au,Pt|Cu,Fe"
    layers_str = st.text_input(
        "多层结构（可选，格式 `Au|Cu` 顶层|基底，同层多元素逗号分隔）", value=""
    )
    declared_layers = _parse_layers_ui(layers_str) if layers_str.strip() else None

    # 图像来源：标定回退（5.1.3 / U#5）
    preloaded: Optional[Spectrum] = None
    if kind == "image":
        preloaded = _image_calibration_flow(primary, sample_id)
        if preloaded is None:
            st.stop()  # 标定未完成，等用户交互

    # 运行按钮
    st.divider()
    col_run, col_pdf = st.columns([1, 1])
    clicked = col_run.button("🚀 运行分析", type="primary", width='stretch')

    if clicked:
        _start_analysis(
            input_paths=[str(primary)],
            sample_id=sample_id or primary.stem,
            detector=detector,
            quant_form=quant_form,
            lod_basis=lod_basis,
            preloaded=preloaded,
            notes=notes,
            declared_layers=declared_layers,
        )

    _render_results_if_any()


# --------------------------------------------------------------------------- #
# 鉴权（U#12）
# --------------------------------------------------------------------------- #
def _auth_gate() -> bool:
    pwd = _auth_password()
    if not pwd:
        st.warning(
            "🔓 **开发开放模式**：未配置密码（`SMARTRUM_UI_PASSWORD` 或 `.streamlit/secrets.toml`），无鉴权。"
            "公开部署前务必设置密码（见 README）。"
        )
        return True
    if st.session_state.get("authed"):
        return True
    st.subheader("🔒 登录")
    with st.form("login"):
        inp = st.text_input("密码", type="password")
        if st.form_submit_button("登录", width='stretch'):
            if inp == pwd:
                st.session_state["authed"] = True
                st.rerun()
            st.error("密码错误")
    return False


def _auth_password() -> str:
    """优先读 st.secrets，回退环境变量 SMARTRUM_UI_PASSWORD（U#12）。"""
    try:
        sec = st.secrets["smartrum"]
        if sec and sec.get("password"):
            return str(sec["password"])
    except Exception:
        pass
    return get_settings().ui_password


# --------------------------------------------------------------------------- #
# 侧栏：状态 + 预算 + 上次成本（U#12 透明）
# --------------------------------------------------------------------------- #
def _render_sidebar() -> None:
    s = get_settings()
    with st.sidebar:
        st.header("⚙️ 运行配置")
        mode = "LLM（DeepSeek）" if s.llm_api_key else "确定性降级（无 key）"
        st.write(f"**Agent 模式**：{mode}")
        if s.llm_api_key:
            st.write(f"**token 预算**：{s.session_budget_tokens:,} / 次分析")
            st.caption("超限则中止 LLM 调用并降级为确定性归属（U#12）。")
        else:
            st.caption("无 API key：决策节点走确定性兜底，不消耗 token。")

        st.divider()
        st.subheader("💰 上次分析成本")
        state = st.session_state.get("analysis_state")
        if state is not None:
            _render_cost(state)
        else:
            st.caption("尚未运行。")


def _render_cost(state) -> None:
    s = get_settings()
    tin = sum(m.tokens_in for m in state.meta)
    tout = sum(m.tokens_out for m in state.meta)
    cost = estimate_cost_yuan(tin, tout, s)
    n_turns = sum(m.n_turns for m in state.meta)
    st.metric("输入 token", f"{tin:,}")
    st.metric("输出 token", f"{tout:,}")
    st.metric("ReAct 轮数", f"{n_turns}")
    st.metric("估算费用", f"¥{cost:.4f}")
    budget = s.session_budget_tokens
    if s.llm_api_key and (tin + tout) > budget:
        st.error(f"⚠ 已超 token 预算（{budget:,}），LLM 降级。")
    elif s.llm_api_key:
        st.caption(f"预算占用 {(tin+tout)/budget*100:.1f}%")


# --------------------------------------------------------------------------- #
# 样品信息表单（5.1.2：含量形态 U#4 + 探测器 U#7 + LOD 口径 U#2）
# --------------------------------------------------------------------------- #
def _parse_layers_ui(spec: str):
    """UI 多层输入 "Au|Cu" -> LayerSpec（顶->底）。空/非法返回 None。"""
    from smartrum.models import LayerSpec
    parts = [p.strip() for p in spec.split("|") if p.strip()]
    if not parts:
        return None
    layer_elements = [[e.strip().capitalize() for e in p.split(",") if e.strip()]
                      for p in parts]
    if not all(layer_elements):
        return None
    try:
        return LayerSpec(n_layers=len(layer_elements), layer_elements=layer_elements)
    except Exception:
        return None


def _sample_form():
    with st.expander("样品信息与分析选项", expanded=True):
        c1, c2 = st.columns(2)
        sample_id = c1.text_input("样品 ID（留空则从文件名/工作表读）", value="")
        notes = c2.text_input("备注（可空）", value="")
        c3, c4, c5 = st.columns(3)
        quant_form = c3.selectbox(
            "定量形态（U#4）", list(_QUANT_FORMS.keys()),
            format_func=lambda k: _QUANT_FORMS[k], index=0, key="quant_form",
        )
        detector = c4.selectbox(
            "探测器类型（U#7）", list(_DETECTORS.keys()),
            format_func=lambda k: _DETECTORS[k], index=0, key="detector",
        )
        lod_basis = c5.selectbox(
            "LOD 口径（U#2）", list(_LOD_BASIS.keys()),
            format_func=lambda k: _LOD_BASIS[k], index=0, key="lod_basis",
        )
        st.caption(
            "形态/探测器/口径会贯穿定量、QC 与报告表头，并在报告 QC 区显式声明。"
        )
    return sample_id, notes, quant_form, detector, lod_basis


# --------------------------------------------------------------------------- #
# 文件选取
# --------------------------------------------------------------------------- #
def _pick_primary(files) -> tuple[Path, str]:
    """多选时优先取表格（xlsx 权威，U#6 图像强度不可靠）；无表格取首个图像。"""
    for f in files:
        if _ext(f.name) in _TABULAR_EXTS:
            return _save_upload(f), "tabular"
    return _save_upload(files[0]), "image"


def _ext(name: str) -> str:
    return Path(name).suffix.lower()


def _save_upload(upfile) -> Path:
    """UploadedFile → 临时文件（load_tabular/load_image 需路径）。"""
    d = Path(tempfile.mkdtemp(prefix="smartrum_upload_"))
    p = d / upfile.name
    p.write_bytes(upfile.getvalue())
    return p


# --------------------------------------------------------------------------- #
# 图像标定回退（5.1.3 / U#5 log 轴 / U#6 强度不可靠）
# --------------------------------------------------------------------------- #
def _image_calibration_flow(img_path: Path, sample_id: str) -> Optional[Spectrum]:
    st.subheader("🖼️ 图像标定")
    st.caption(
        "图像数字化需 4 个标定点：依次点击图像上 2 个 X 轴刻度 + 2 个 Y 轴刻度位置，"
        "再在下方填入对应刻度值（keV / 计数）。Y 轴为对数刻度时勾选下方选项（U#5）。"
    )

    calib = st.session_state.setdefault("calib", _new_calib_state())
    clicks = calib["clicks"]

    # 点击取像素坐标（新点击 append，封顶 4 个）
    if _HAS_IMG_COORDS:
        coord = _img_coords(str(img_path), key="img_calib", use_column_width=True)
        if coord is not None and coord != calib.get("last_click") and len(clicks) < 4:
            calib["last_click"] = coord
            clicks.append({"x": int(coord["x"]), "y": int(coord["y"])})
            st.rerun()
        targets = [
            "X 点 1（像素列 → keV）", "X 点 2（像素列 → keV）",
            "Y 点 1（像素行 → 计数）", "Y 点 2（像素行 → 计数）",
        ]
        if len(clicks) < 4:
            st.info(f"👆 请点击图像：**{targets[len(clicks)]}**（已点击 {len(clicks)}/4）")
        else:
            st.success("4 个像素点已采集，确认下方刻度值后数字化。")
    else:
        st.warning("未安装 streamlit-image-coordinates → 请在下方手填 4 个像素坐标。")

    # 刻度值 + 像素（点击则只读显示，否则手填 number_input）
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**X 轴（像素列 → keV）**")
        x0_px = _px_field("x0_px", clicks, 0, "x", "X 点1 像素列")
        x0_kev = st.number_input("X 点1 keV", value=0.0, format="%.3f", key="x0_kev")
        x1_px = _px_field("x1_px", clicks, 1, "x", "X 点2 像素列")
        x1_kev = st.number_input("X 点2 keV", value=40.0, format="%.3f", key="x1_kev")
    with c2:
        st.markdown("**Y 轴（像素行 → 计数）**")
        y0_py = _px_field("y0_py", clicks, 2, "y", "Y 点1 像素行")
        y0_val = st.number_input("Y 点1 计数", value=100.0, format="%.2f", key="y0_val")
        y1_py = _px_field("y1_py", clicks, 3, "y", "Y 点2 像素行")
        y1_val = st.number_input("Y 点2 计数", value=10000.0, format="%.2f", key="y1_val")
    y_log = st.checkbox("Y 轴为对数刻度（U#5）", value=calib["log"], key="y_log")
    calib["log"] = y_log

    cc1, cc2 = st.columns([1, 2])
    if cc1.button("↺ 重置标定", width='stretch'):
        st.session_state["calib"] = _new_calib_state()
        st.rerun()

    pts = {"x0_px": x0_px, "x1_px": x1_px, "y0_py": y0_py, "y1_py": y1_py}
    if not _ready(pts):
        cc2.info("需 4 个像素坐标齐全，且 X 两点 / Y 两点像素各异。")
        return _cached_spectrum()

    if cc2.button("📐 数字化图像", type="primary", width='stretch'):
        cal = _build_calibration(pts, x0_kev, x1_kev, y0_val, y1_val, y_log)
        try:
            sp = load_image(img_path, calibration=cal, sample_id=sample_id or None)
        except CalibrationNeeded as e:
            st.error(f"数字化失败：{e}。请检查标定点是否落在曲线上。")
            return None
        except Exception as e:  # noqa: BLE001
            st.error(f"数字化异常：{e}")
            return None
        st.session_state["image_spectrum"] = sp
        e_lo, e_hi = float(sp.energy_np[0]), float(sp.energy_np[-1])
        st.success(f"✅ 已数字化：{sp.n_channels} 通道，能量 {e_lo:.2f}–{e_hi:.2f} keV"
                   "（强度不可靠 U#6 → 仅定性/降置信定量）")
        return sp

    return _cached_spectrum()


def _new_calib_state() -> dict:
    return {"clicks": [], "log": False, "last_click": None}


def _px_field(key: str, clicks: list, idx: int, axis: str, label: str) -> int:
    """点击路径下只读显示像素；无点击则手填 number_input。"""
    if len(clicks) > idx:
        px = int(clicks[idx][axis])
        st.text(f"{label}: 像素 {px}（已点击）")
        return px
    return int(st.number_input(f"{label}", value=0, step=1, key=key))


def _ready(pts: dict) -> bool:
    return pts["x0_px"] != pts["x1_px"] and pts["y0_py"] != pts["y1_py"]


def _cached_spectrum() -> Optional[Spectrum]:
    cached = st.session_state.get("image_spectrum")
    if cached is not None:
        st.caption("✓ 使用已数字化的光谱（重置标定或重新上传可更新）。")
    return cached


def _build_calibration(pts: dict, x0_kev: float, x1_kev: float,
                       y0_val: float, y1_val: float, y_log: bool) -> Calibration:
    """UI 标定 → io.image.Calibration。

    Y 轴对数时（U#5）：用户填的是刻度显示值（如 10/1000），_trace_and_map 期望 log10(counts)，
    故此处取 log10 转换，让用户按"看到啥填啥"操作。
    """
    if y_log:
        yv0 = math.log10(y0_val) if y0_val > 0 else 0.0
        yv1 = math.log10(y1_val) if y1_val > 0 else 0.0
    else:
        yv0, yv1 = y0_val, y1_val
    return Calibration(
        x_px0=int(pts["x0_px"]), x_kev0=float(x0_kev),
        x_px1=int(pts["x1_px"]), x_kev1=float(x1_kev),
        y_px0=int(pts["y0_py"]), y_val0=float(yv0),
        y_px1=int(pts["y1_py"]), y_val1=float(yv1),
        y_is_log=bool(y_log),
    )


# --------------------------------------------------------------------------- #
# 运行分析（线程 + 队列 + 流式思考轨迹）
# --------------------------------------------------------------------------- #
def _start_analysis(*, input_paths, sample_id, detector, quant_form, lod_basis,
                    preloaded, notes, declared_layers=None) -> None:
    st.session_state["analysis_state"] = None
    st.session_state["analysis_error"] = None
    st.session_state["run_id"] = st.session_state.get("run_id", 0) + 1
    s = get_settings()
    budget = s.session_budget_tokens if s.llm_api_key else None

    with st.sidebar:
        st.divider()
        st.subheader("🧠 思考轨迹")
        _render_analysis_stream(
            input_paths=input_paths, sample_id=sample_id, detector=detector,
            quant_form=quant_form, lod_basis=lod_basis, preloaded=preloaded,
            budget=budget, declared_layers=declared_layers,
        )


def _render_analysis_stream(*, input_paths, sample_id, detector, quant_form,
                            lod_basis, preloaded, budget, declared_layers=None) -> None:
    """worker 线程跑 run_one，主线程按事件渲染思考轨迹。

    每次工具调用（调用+结果）用一个浅色背景框包裹，便于区分；emit_result 无
    结果事件，单独一框；text（思考）走 blockquote。
    """
    q: queue.Queue = queue.Queue()

    def worker() -> None:
        try:
            state = run_one(
                input_paths, sample_id=sample_id, detector=detector,
                quant_form=quant_form, lod_basis=lod_basis,
                preloaded_spectrum=preloaded, budget_tokens=budget,
                declared_layers=declared_layers,
                on_event=lambda kind, data: q.put(("event", kind, data)),
            )
            q.put(("done", state))
        except Exception as e:  # noqa: BLE001
            q.put(("error", str(e), traceback.format_exc()))

    threading.Thread(target=worker, daemon=True).start()
    st.markdown("⏳ 启动 Agent DAG（Load→Calib→Baseline→Detect→Assign→Quant→QC→Render→Report）…")

    pending: dict | None = None  # 缓冲 tool_use，等配对 tool_result 一起入框
    while True:
        try:
            item = q.get(timeout=0.5)
        except queue.Empty:
            continue
        tag = item[0]
        if tag == "event":
            kind, data = item[1], item[2]
            if kind == "text":
                st.markdown(f"> 💭 {data.get('text', '')}")
            elif kind == "tool_use":
                if data.get("name") == "emit_result":
                    _tool_box(data.get("name", "?"), data.get("input", {}))
                    pending = None
                else:
                    pending = data  # 等结果一起入框
            elif kind == "tool_result":
                if pending is not None:
                    _tool_box(pending.get("name", "?"), pending.get("input", {}),
                              result=data.get("out", {}))
                    pending = None
                else:  # 兜底：无配对调用
                    _tool_box(data.get("name", "?"), {}, result=data.get("out", {}))
        elif tag == "done":
            st.session_state["analysis_state"] = item[1]
            st.session_state["analysis_error"] = None
            st.markdown("✅ **分析完成**")
            return
        elif tag == "error":
            st.session_state["analysis_state"] = None
            st.session_state["analysis_error"] = (item[1], item[2])
            st.error(f"分析失败：{item[1]}")
            with st.expander("traceback"):
                st.code(item[2], language="python")
            return


def _tool_box(name: str, args: dict, *, result: dict | None = None) -> None:
    """一次工具调用 → 浅色背景框（调用名+入参，可选结果）。内容 HTML 转义防注入。"""

    def esc(s) -> str:
        return html.escape(str(s), quote=False)

    parts = [f"<b>🔧 调用</b> <code>{esc(name)}</code>"]
    if args:
        parts.append(f"<code>{esc(args)}</code>")
    if result is not None:
        out_s = str(result)
        if len(out_s) > 300:
            out_s = out_s[:300] + "…"
        parts.append(
            f'<div style="margin-top:4px;color:#4a5260">← <code>{esc(name)}</code> '
            f'→ {esc(out_s)}</div>')
    st.markdown(
        '<div style="background:#f5f7fa; border-left:3px solid #4c72b0; '
        'border-radius:4px; padding:6px 10px; margin:6px 0">'
        + "".join(parts) + "</div>",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# 结果预览（5.1.5）+ 节点轨迹 + 一键导出 PDF（5.1.6）
# --------------------------------------------------------------------------- #
def _render_results_if_any() -> None:
    err = st.session_state.get("analysis_error")
    if err:
        st.error(f"分析失败：{err[0]}")
        with st.expander(" traceback"):
            st.code(err[1], language="python")
        return

    state = st.session_state.get("analysis_state")
    if state is None:
        return

    st.divider()
    st.header("📊 分析结果")

    # 光谱图
    if state.plot_path and Path(state.plot_path).exists():
        st.subheader("光谱图")
        st.image(state.plot_path, width='stretch')
    else:
        st.warning("未生成光谱图。")

    c1, c2 = st.columns(2)
    with c1:
        _render_qualitative(state)
    with c2:
        _render_quantitative(state)

    _render_qc(state)

    with st.expander("🛤️ 节点轨迹（Agent 决策）", expanded=False):
        _render_trajectory(state)

    _render_pdf_export(state)


def _render_qualitative(state) -> None:
    st.subheader("定性分析")
    asgn = [a for a in state.assignments if a.element]
    if not asgn:
        st.caption("无已归属元素。")
        return
    rows = [{
        "元素": a.element, "谱线": a.line, "理论 keV": f"{a.theoretical_kev:.3f}",
        "Δ keV": f"{a.delta_kev:+.3f}", "状态": a.confidence.value,
        "自洽": "✓" if a.consistency_ok else "✗",
    } for a in sorted(asgn, key=lambda x: x.theoretical_kev)]
    st.dataframe(rows, width='stretch', hide_index=True)
    if state.artifact_peaks:
        st.caption(f"另剔除 {len(state.artifact_peaks)} 个假/非元素峰（pile-up/escape/散射，U#3）。")


def _render_quantitative(state) -> None:
    st.subheader("定量分析")
    if not state.quant:
        st.caption("无定量结果。")
        return
    tier = state.quant[0].tier.value
    form = state.quant[0].form.value
    total = sum(q.concentration for q in state.quant)
    rows = [{
        "元素": q.element, "浓度": f"{q.concentration:.3f}", "单位": q.form.value,
        "检出": "是" if q.detected else "<LOD", "备注": q.note,
    } for q in state.quant]
    st.dataframe(rows, width='stretch', hide_index=True)
    st.caption(f"Tier={tier} · 形态={form} · 浓度和={total:.2f}"
               f"{'（强度不可靠，仅半定量 U#6）' if state.spectrum and state.spectrum.intensity_unreliable else ''}")


def _render_qc(state) -> None:
    st.subheader("质控信息")
    if state.qc is None:
        st.caption("无质控信息。")
        return
    st.metric("整体置信度", f"{state.qc.overall_confidence:.3f}")
    rows = [{
        "元素": e.element, "LOD": f"{e.lod:.4g}", "置信度": f"{e.confidence:.3f}",
        "检出": "是" if e.detected else "否",
    } for e in state.qc.elements]
    st.dataframe(rows, width='stretch', hide_index=True)
    st.caption(f"LOD 口径={state.qc.lod_basis.value}（U#2）· 探测器={state.qc.detector.value}（U#7）")
    if state.qc.calibration_note:
        st.info(state.qc.calibration_note)


def _render_trajectory(state) -> None:
    rows = [{
        "节点": m.name, "成功": "✓" if m.ok else "✗", "action": m.action,
        "轮数": m.n_turns, "入 token": m.tokens_in, "出 token": m.tokens_out,
        "耗时 s": f"{m.elapsed_s:.2f}", "警告": "; ".join(m.warnings),
    } for m in state.meta]
    st.dataframe(rows, width='stretch', hide_index=True)
    names = [m.name for m in state.meta]
    st.caption(" → ".join(names))


def _render_pdf_export(state) -> None:
    st.subheader("📄 导出 PDF 报告")
    if state.report is None:
        st.error("无报告对象（前置可能缺失），无法导出。")
        return
    templates = available_templates()
    tpl = st.selectbox("报告模板", templates, key="pdf_template")
    if not st.button("生成 PDF", type="primary"):
        # 若已生成过，保留下载按钮
        if st.session_state.get("pdf_bytes"):
            st.download_button(
                "⬇ 下载 PDF", st.session_state["pdf_bytes"],
                file_name=st.session_state.get("pdf_name", "report.pdf"),
                mime="application/pdf",
            )
        return

    try:
        ctx = build_report_context(
            state.report, created_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
        )
        s = get_settings()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = s.output_dir / ts
        out_dir.mkdir(parents=True, exist_ok=True)
        sid = state.sample_id or "sample"
        out_path = out_dir / f"{sid}_report.pdf"
        p = render_pdf(ctx, template=tpl, out_path=out_path)
        st.session_state["pdf_bytes"] = p.read_bytes()
        st.session_state["pdf_name"] = p.name
        st.success(f"已生成：`{p}`")
        st.download_button(
            "⬇ 下载 PDF", st.session_state["pdf_bytes"],
            file_name=p.name, mime="application/pdf",
        )
    except Exception as e:  # noqa: BLE001
        st.error(f"PDF 生成失败：{e}")


# --------------------------------------------------------------------------- #
# 样式
# --------------------------------------------------------------------------- #
def _apply_css() -> None:
    st.markdown(
        """
        <style>
        .stMetric { background: #f7f9fc; border: 1px solid #e3e8ef; border-radius: 6px; padding: 8px; }
        </style>
        """,
        unsafe_allow_html=True,
    )


__all__ = ["main"]


if __name__ == "__main__":
    main()
