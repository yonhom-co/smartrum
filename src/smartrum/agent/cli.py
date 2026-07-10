"""Agent CLI：让 Agent 自主跑通数据输入到报告。

python -m smartrum.agent.cli <光谱数据.xlsx|csv> [--print] [--state]
"""

from __future__ import annotations

import sys

from smartrum.agent.flows.pipeline import run_one


def _print(state) -> None:
    print(f"\n=== Agent 分析完成：{state.sample_id} ===")
    print(f"输入: {state.input_paths[0] if state.input_paths else '-'}")
    print(f"来源: {state.spectrum.source.value if state.spectrum else '-'}")

    # 节点轨迹（决策展示）
    print("\n[节点轨迹]")
    for m in state.meta:
        flag = "✓" if m.ok else "✗"
        extra = f" ({(';'.join(m.warnings))})" if m.warnings else ""
        print(f"  {flag} {m.name:14} action={m.action}{extra}")

    if state.assignments:
        asgn = [a for a in state.assignments if a.element]
        print(f"\n[定性] {len(asgn)} 元素（offset={state.energy_offset:+.3f} keV）")
        for a in sorted(asgn, key=lambda x: x.theoretical_kev)[:12]:
            print(f"  {a.element:4} {a.line:5} {a.theoretical_kev:7.3f} Δ={a.delta_kev:+.3f} {a.confidence.value}")

    if state.quant:
        print(f"\n[定量] tier={state.quant[0].tier.value} form={state.quant[0].form.value} "
              f"sum={sum(q.concentration for q in state.quant):.2f}")
        for q in state.quant[:8]:
            print(f"  {q.element:4} {q.concentration:9.4f}")

    if state.qc:
        print(f"\n[质控] 整体置信度={state.qc.overall_confidence:.3f}")
    if state.plot_path:
        print(f"\n[图] {state.plot_path}")
    if state.report is None:
        print("\n⚠ 报告未生成（前置可能缺失）")


def _parse_layers(spec: str):
    """解析 --layers "Au|Cu" / "Au,Pt|Cu,Fe" -> LayerSpec（顶->底）。"""
    from smartrum.models import LayerSpec

    parts = [p.strip() for p in spec.split("|") if p.strip()]
    if not parts:
        return None
    layer_elements = []
    for p in parts:
        els = [e.strip().capitalize() for e in p.split(",") if e.strip()]
        layer_elements.append(els)
    return LayerSpec(n_layers=len(layer_elements), layer_elements=layer_elements)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("用法: python -m smartrum.agent.cli <光谱数据.xlsx|csv> "
              "[--print] [--state] [--pdf [--template default|custom]] "
              '[--layers "Au|Cu"]')
        return 2
    path = argv[0]
    declared_layers = None
    if "--layers" in argv:
        i = argv.index("--layers")
        if i + 1 < len(argv):
            declared_layers = _parse_layers(argv[i + 1])
    state = run_one([path], declared_layers=declared_layers)
    if "--print" in argv or "--state" in argv or "--pdf" in argv or len(argv) == 1:
        _print(state)
    if "--state" in argv:
        from smartrum.config import get_settings
        s = get_settings()
        p = state.save(s.output_dir / f"{state.sample_id}_state.json")
        print(f"\n[state] {p}")
    if "--pdf" in argv:
        _emit_pdf(state, argv)
    return 0


def _emit_pdf(state, argv: list[str]) -> None:
    """阶段4：渲染 PDF 报告。"""
    if state.report is None:
        print("\n⚠ 无报告，无法生成 PDF（前置可能缺失）")
        return
    from datetime import datetime

    from smartrum.report.context import build
    from smartrum.report.render import render_pdf

    template = "default"
    if "--template" in argv:
        i = argv.index("--template")
        if i + 1 < len(argv):
            template = argv[i + 1]
    ctx = build(state.report, created_at=datetime.now().strftime("%Y-%m-%d %H:%M"))
    pdf = render_pdf(ctx, template=template)
    print(f"\n[PDF] {pdf}")


if __name__ == "__main__":
    raise SystemExit(main())
