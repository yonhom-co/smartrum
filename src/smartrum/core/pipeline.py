"""出口 CLI：领域内核端到端流水线（无 LLM）。

跑 2.2→2.10：加载→本底→寻峰→归属→定量→质控→渲染。
终端打印定性元素列表 + 定量表 + LOD 表，并产出光谱图 PNG。
这是「去 LLM 风险」的关键里程碑 M1。
"""

from __future__ import annotations

import sys
from pathlib import Path

from smartrum.config import get_settings
from smartrum.core.baseline import estimate_baseline, net_spectrum
from smartrum.core.elements import assign_elements
from smartrum.core.peaks import detect_peaks
from smartrum.core.plotting import render_spectrum
from smartrum.core.qc import compute_qc
from smartrum.core.quant import quantify
from smartrum.io.tabular import load_tabular
from smartrum.models import AnalysisReport, DetectorType, ConcentrationForm, LodBasis, SampleInfo


def analyze(path: str | Path) -> AnalysisReport:
    """端到端分析一条光谱。"""
    settings = get_settings()
    settings.ensure_dirs()

    spectrum = load_tabular(path)
    baseline = estimate_baseline(spectrum.counts_np)
    peaks = detect_peaks(spectrum.energy_np, spectrum.counts_np, baseline)
    assignments, artifacts, offset = assign_elements(
        peaks, energy_uncalibrated=spectrum.energy_uncalibrated
    )
    quant = quantify(
        assignments, peaks,
        detector=DetectorType.SDD,
        form=ConcentrationForm.WT_PCT,
        intensity_unreliable=spectrum.intensity_unreliable,
    )
    qc = compute_qc(
        spectrum, baseline, peaks, assignments, quant,
        detector=DetectorType.SDD,
        lod_basis=LodBasis.PEAK_CHANNEL,
        form=ConcentrationForm.WT_PCT,
    )
    plot_path = render_spectrum(
        spectrum, baseline=baseline, peaks=peaks, assignments=assignments,
        out_path=settings.output_dir / f"{spectrum.sample_id}_spectrum.png",
        energy_offset_applied=offset,
    )

    return AnalysisReport(
        sample=SampleInfo(
            sample_id=spectrum.sample_id,
            source=spectrum.source,
            input_paths=[str(path)],
            detector=DetectorType.SDD,
            quant_form=ConcentrationForm.WT_PCT,
            notes=spectrum.notes,
        ),
        spectrum=spectrum,
        baseline=baseline.tolist(),
        peaks=peaks,
        assignments=assignments,
        quant=quant,
        qc=qc,
        artifact_peaks=artifacts,
        plot_path=str(plot_path),
    )


def _print_report(report: AnalysisReport) -> None:
    print(f"\n=== 光谱分析报告：{report.sample.sample_id} ===")
    print(f"来源: {report.sample.source.value} | 通道: {report.spectrum.n_channels} "
          f"| 能量: {report.spectrum.energy_range()[0]:.2f}–{report.spectrum.energy_range()[1]:.2f} keV")
    if report.spectrum.energy_uncalibrated:
        print("⚠ 能量轴可信性存疑 (U#1)")
    if report.spectrum.intensity_unreliable:
        print("⚠ 强度不可靠 (U#6, 图像来源)")

    asgn = [a for a in report.assignments if a.element]
    print(f"\n[定性] {len(asgn)} 个元素归属 ({len(report.artifact_peaks)} 个伪峰已剔除):")
    for a in sorted(asgn, key=lambda x: x.theoretical_kev):
        print(f"  {a.element:4} {a.line:5} {a.theoretical_kev:7.3f} keV  Δ={a.delta_kev:+.3f}  "
              f"{a.confidence.value:10} 自洽={a.consistency_ok}")

    print(f"\n[定量] Tier {report.quant[0].tier.value if report.quant else '-'}, 形态={report.quant[0].form.value if report.quant else '-'}:")
    tot = sum(q.concentration for q in report.quant)
    for q in report.quant:
        print(f"  {q.element:4} {q.concentration:9.4f} {q.form.value:10}  net={q.net_counts:10.0f}  S={q.sensitivity:.4f}")
    print(f"  合计 = {tot:.2f}")

    if report.qc:
        print(f"\n[质控] 整体置信度={report.qc.overall_confidence:.3f}  探测器={report.qc.detector.value}")
        print(f"  {report.qc.calibration_note}")
        for el in sorted(report.qc.elements, key=lambda x: -x.confidence):
            print(f"  {el.element:4} LOD={el.lod:9.5f}  conf={el.confidence:.3f}  det={el.detected}  | {el.note}")

    print(f"\n[图] {report.plot_path}")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("用法: python -m smartrum.core.pipeline <光谱数据.xlsx|csv> [--print]")
        return 2
    path = argv[0]
    report = analyze(path)
    if "--print" in argv or len(argv) == 1:
        _print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
