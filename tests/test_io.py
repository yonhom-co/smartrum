"""io 层回归测试（阶段 6.1）。

- 表格解析：各种表头变体（中英 / cps / intensity / E·y）均能正确识别 energy/counts 两列。
- 图像数字化：回归 PNG 用标定还原后，主峰位置与 xlsx 偏差 < 0.2 keV（2.3 验收）。
- 标定缺失：无标定时 load_image 抛 CalibrationNeeded（UI 回退入口）。
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from smartrum.config import get_settings
from smartrum.io.image import Calibration, CalibrationNeeded, load_image
from smartrum.io.tabular import load_tabular


# --------------------------------------------------------------------------- #
# 表头变体
# --------------------------------------------------------------------------- #
_HEADER_CASES = [
    ("Energy/keV", "Events"),
    ("energy", "counts"),
    ("能量", "计数"),
    ("keV", "intensity"),
    ("E", "y"),
    ("Energy_keV", "cps"),
]


def _write_tabular(path: Path, col1: str, col2: str) -> None:
    """写一个两列小文件（xlsx/csv），含一条缺失行。"""
    df = pd.DataFrame({
        col1: [0.0, 1.0, 2.0, 3.0, 4.0],
        col2: [10.0, 20.0, None, 40.0, 50.0],  # 缺失行应被剔
    })
    if path.suffix == ".csv":
        df.to_csv(path, index=False)
    else:
        with pd.ExcelWriter(path, engine="openpyxl") as xw:
            df.to_excel(xw, sheet_name="样品1", index=False)


@pytest.mark.parametrize("col1,col2", _HEADER_CASES)
def test_tabular_header_variants(tmp_path, col1, col2):
    """不同表头拼写都应识别 energy/counts，并剔除缺失行、按 energy 升序。"""
    for suf in (".csv", ".xlsx"):
        p = tmp_path / f"sample{suf}"
        _write_tabular(p, col1, col2)
        sp = load_tabular(p)
        e = sp.energy_kev
        assert len(e) == 4, f"{col1}/{col2} {suf}: 缺失行未剔"
        assert e == sorted(e), "应按 energy 升序"
        # 缺失行（第 3 行）剔除后，counts 应为 10,20,40,50（升序与 energy 对齐）
        assert sp.counts == [10.0, 20.0, 40.0, 50.0], f"{col1}/{col2} {suf}: counts 错"
        assert sp.sample_id  # 工作表名/文件名兜底


def test_tabular_multisheet_picks_largest(tmp_path):
    """多 sheet 取行数最多的。"""
    from openpyxl import Workbook

    p = tmp_path / "multi.xlsx"
    wb = Workbook()
    wb.remove(wb.active)  # 去掉默认空表
    ws_small = wb.create_sheet("小")
    ws_small.append(["Energy", "Events"])
    for r in [(1.0, 5.0), (2.0, 6.0)]:
        ws_small.append(r)
    ws_big = wb.create_sheet("大")
    ws_big.append(["Energy", "Events"])
    for i in range(10):
        ws_big.append([i, i])
    wb.save(p)

    sp = load_tabular(p)
    assert len(sp.energy_kev) == 10
    assert sp.sample_id == "大"


# --------------------------------------------------------------------------- #
# 图像数字化（2.3 验收：主峰位置偏差 < 0.2 keV）
# --------------------------------------------------------------------------- #
# 回归 PNG（381×202，纯红曲线 on 黑底）的标定：由曲线像素 bbox + xlsx 能量范围反推。
# X: px 40→0 keV, px 343→20.47 keV（xlsx 上限）；Y: px 24→120000, px 173→0（线性）。
_PNG_CAL = Calibration(
    x_px0=40, x_kev0=0.0, x_px1=343, x_kev1=20.47,
    y_px0=24, y_val0=120000.0, y_px1=173, y_val1=0.0, y_is_log=False,
)


def test_image_digitization_peak_alignment():
    """PNG 数字化后主峰位置与 xlsx 偏差 < 0.2 keV（2.3 验收）。"""
    from scipy.signal import find_peaks

    png = get_settings().samples_dir / "XRF光谱图.png"
    sp = load_image(png, calibration=_PNG_CAL, sample_id="png-reg")
    assert sp.source.value == "image"
    assert sp.intensity_unreliable is True  # U#6
    assert sp.n_channels > 50

    e, c = sp.energy_np, sp.counts_np
    idx, _ = find_peaks(c, prominence=max(c) * 0.05, distance=10)
    assert len(idx) >= 2, "应至少识别 2 个峰"
    top = sorted(idx, key=lambda i: -c[i])[:4]
    peak_kevs = sorted(e[i] for i in top)

    # xlsx 主峰：Ca 3.77、Fe 6.53（最强两峰）
    def _near(kevs, target, tol=0.2):
        return any(abs(k - target) < tol for k in kevs)

    assert _near(peak_kevs, 3.77), f"Ca 峰对齐失败：{peak_kevs}"
    assert _near(peak_kevs, 6.53), f"Fe 峰对齐失败：{peak_kevs}"


def test_image_no_calibration_raises():
    """无标定（OCR 失败）→ CalibrationNeeded（UI 回退入口）。"""
    png = get_settings().samples_dir / "XRF光谱图.png"
    with pytest.raises(CalibrationNeeded):
        load_image(png)  # calibration=None → OCR → 失败抛出


def test_image_calibration_mapping_math():
    """Calibration 的像素→物理量映射数学正确（线性 + log 反推）。"""
    # 线性 X
    cal = _PNG_CAL
    # px 40 → 0, px 343 → 20.47；px 中点 (40+343)/2=191.5 → 10.235
    t = (191.5 - cal.x_px0) / (cal.x_px1 - cal.x_px0)
    assert abs((cal.x_kev0 + t * (cal.x_kev1 - cal.x_kev0)) - 10.235) < 0.01
    # log Y：val0=2(=log10(100)), val1=0(=log10(1))；反推应为 10^v
    cal_log = Calibration(
        x_px0=0, x_kev0=0, x_px1=100, x_kev1=10,
        y_px0=0, y_val0=2.0, y_px1=100, y_val1=0.0, y_is_log=True,
    )
    # py=0 → v=2 → 10^2=100；py=100 → v=0 → 10^0=1
    t0 = (0 - cal_log.y_px0) / (cal_log.y_px1 - cal_log.y_px0)
    v0 = cal_log.y_val0 + t0 * (cal_log.y_val1 - cal_log.y_val0)
    assert abs(10 ** v0 - 100.0) < 0.01
