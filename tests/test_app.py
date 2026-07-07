"""阶段 5 UI/集成回归测试。

覆盖阶段 5 引入的加性改动：
- preloaded_spectrum 路径（图像来源 UI 标定数字化后端到端跑通，U#6 标记保留）。
- ReactCtx token 预算上限（U#12：超限中止 LLM 并降级）。
- streamlit_app 可导入且暴露 main()。
全部确定性（无真实 LLM）。
"""

from __future__ import annotations

import pytest

from smartrum.config import get_settings


# --------------------------------------------------------------------------- #
# 固定件：强制确定性路径（同 test_agent.det 的语义，独立定义避免跨文件耦合）
# --------------------------------------------------------------------------- #
@pytest.fixture
def det(monkeypatch, tmp_path):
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
def xlsx_path() -> str:
    return str(get_settings().samples_dir / "XRF光谱数据.xlsx")


# --------------------------------------------------------------------------- #
# preloaded_spectrum：图像来源端到端跑通（LoadNode 用 preloaded，ImageCalib 直通）
# --------------------------------------------------------------------------- #
def test_preloaded_image_spectrum_completes(det, xlsx_path):
    """UI 已标定数字化的图像 Spectrum → 全 9 节点跑通，source=image / intensity_unreliable 保留。"""
    from smartrum.agent.flows.pipeline import run_one
    from smartrum.io.tabular import load_tabular
    from smartrum.models import DataSource

    sp = load_tabular(xlsx_path)
    sp.source = DataSource.IMAGE
    sp.intensity_unreliable = True  # U#6

    r = run_one([xlsx_path], preloaded_spectrum=sp, sample_id="img-ui")

    names = [m.name for m in r.meta]
    assert names == [
        "Load", "ImageCalib", "Baseline", "DetectPeaks",
        "Assign", "Anomaly", "FPInvert", "Quant", "QC", "Render", "Interpret", "Report",
    ]
    assert all(m.ok for m in r.meta), [(m.name, m.warnings) for m in r.meta if not m.ok]
    assert r.report is not None
    # source / 强度标记穿透到最终 spectrum 与报告
    assert r.spectrum.source == DataSource.IMAGE
    assert r.spectrum.intensity_unreliable is True
    assert r.report.sample.source == DataSource.IMAGE
    # ImageCalib 对已标定图像应直通（action=default，非 needs_calib）
    ic = next(m for m in r.meta if m.name == "ImageCalib")
    assert ic.action == "default"
    assert ic.ok is True


def test_preloaded_image_overrides_file_loading(det, xlsx_path, tmp_path):
    """preloaded_spectrum 存在时，LoadNode 不读文件（即使 input_paths 指向不存在路径）。"""
    from smartrum.agent.flows.pipeline import run_one
    from smartrum.io.tabular import load_tabular
    from smartrum.models import DataSource

    sp = load_tabular(xlsx_path)
    sp.source = DataSource.IMAGE
    bogus = tmp_path / "does-not-exist.png"
    r = run_one([str(bogus)], preloaded_spectrum=sp, sample_id="img-bypass")
    # 跑通即说明没去读 bogus 路径
    assert r.report is not None
    assert r.spectrum.source == DataSource.IMAGE


# --------------------------------------------------------------------------- #
# ReactCtx token 预算上限（U#12）
# --------------------------------------------------------------------------- #
class _FakeUsage:
    prompt_tokens = 100
    completion_tokens = 0


class _FakeMsg:
    def __init__(self):
        self.content = None
        self.tool_calls = None


class _FakeChoice:
    def __init__(self):
        self.message = _FakeMsg()


class _FakeResp:
    usage = _FakeUsage()
    choices = [_FakeChoice()]


class _FakeCreate:
    def __init__(self):
        self.calls = 0

    def __call__(self, **kw):
        self.calls += 1
        return _FakeResp()


class _FakeClient:
    def __init__(self):
        self.chat = type("C", (), {"completions": type("P", (), {"create": _FakeCreate()})})()


def test_budget_exceeded_aborts_llm(monkeypatch, tmp_path):
    """U#12：token 预算超限 → run_react 不再调 LLM，立即降级返回。"""
    import smartrum.agent.react as react
    from smartrum.agent.react import ReactCtx, get_react_ctx, run_react, set_react_ctx

    fake = _FakeClient()
    monkeypatch.setattr(react, "_client", lambda: fake)

    # 预算=1：首次调用 usage=100 即越线
    set_react_ctx(ReactCtx(budget_tokens=1))
    try:
        out = run_react("test prompt", {}, max_turns=4)
    finally:
        set_react_ctx(None)

    assert out.degraded is True
    assert any("预算" in w for w in out.warnings)
    # 只调了一次 LLM 即被预算中止（不是 max_turns 轮）
    assert fake.chat.completions.create.calls == 1
    # ctx 累计 spent 已更新
    ctx = get_react_ctx()
    assert ctx is None  # finally 已清


def test_budget_none_no_abort(monkeypatch, tmp_path):
    """budget_tokens=None（CLI/默认）时 run_react 不受预算限制，正常走完循环。"""
    import smartrum.agent.react as react
    from smartrum.agent.react import ReactCtx, run_react, set_react_ctx

    fake = _FakeClient()
    monkeypatch.setattr(react, "_client", lambda: fake)

    set_react_ctx(ReactCtx(budget_tokens=None))  # 无预算
    try:
        out = run_react("test prompt", {}, max_turns=2, max_retries=0)
    finally:
        set_react_ctx(None)

    # 无 tool_calls → 退化收口（非预算原因）；max_retries=0 故只 1 次调用
    assert out.degraded is True
    assert not any("预算" in w for w in out.warnings)
    assert fake.chat.completions.create.calls == 1


# --------------------------------------------------------------------------- #
# streamlit_app 可导入（冒烟）
# --------------------------------------------------------------------------- #
def test_streamlit_app_imports():
    import smartrum.app.streamlit_app as app

    assert callable(app.main)
    # 选项映射齐备（U#4/U#7/U#2）
    assert set(app._QUANT_FORMS) == {"wt%", "at%", "ppm", "oxide_wt%"}
    assert set(app._DETECTORS) == {"sdd", "si_pin"}
    assert set(app._LOD_BASIS) == {"peak_channel", "fwhm_window"}


def test_estimate_cost_yuan_returns_float():
    from smartrum.config import estimate_cost_yuan

    c = estimate_cost_yuan(1_000_000, 500_000)
    assert isinstance(c, float)
    assert c > 0


# --------------------------------------------------------------------------- #
# run_one 接受新参数（on_event/budget_tokens）且默认不破坏旧行为
# --------------------------------------------------------------------------- #
def test_run_one_accepts_new_params(det, xlsx_path):
    """run_one 新增 on_event/budget_tokens/preloaded_spectrum，默认值等价于阶段 3 行为。"""
    from smartrum.agent.flows.pipeline import run_one

    events: list = []

    def cb(kind, data):
        events.append((kind, data))

    r = run_one([xlsx_path], on_event=cb, budget_tokens=50000)
    assert r.report is not None
    # 确定性路径不调 LLM → 无 ReAct 事件，但回调签名可用
    assert isinstance(events, list)


def test_run_one_budget_triggers_no_llm_in_det_path(det, xlsx_path):
    """确定性路径（无 key）下 budget 不会误触发：仍跑通且不调 LLM。"""
    from smartrum.agent.flows.pipeline import run_one

    r = run_one([xlsx_path], budget_tokens=1)  # 极小预算
    assert r.report is not None
    # 无 key → Assign 走确定性，不消耗 token，预算不影响结果
    am = next(m for m in r.meta if m.name == "Assign")
    assert am.ok
    assert am.tokens_in == 0 and am.tokens_out == 0
