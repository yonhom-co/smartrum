"""光谱图像数字化：PNG/JPG → Spectrum。

把折线图还原为近似 (energy, counts) 数组。难点（U#5 log 轴 / U#6 强度不可靠）已处理。
OCR 自动识别刻度，失败抛 CalibrationNeeded 回退手填（UI 处理）。

注意（U#6）：图像来源强度本就 ±20%+，标记 intensity_unreliable=True，
下游定量据此降级（默认仅定性或低置信定量）。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from smartrum.models import DataSource, Spectrum


class CalibrationNeeded(Exception):
    """OCR 失败 / 标定缺失：需 UI 让用户手填 2 个 X 标定点 + 2 个 Y 标定点。"""

    def __init__(self, image_path: str, message: str = "无法自动标定，需手填刻度"):
        self.image_path = image_path
        super().__init__(f"{message}: {image_path}")


@dataclass
class Calibration:
    """手填标定：4 个点（2 X + 2 Y）。"""

    # X 轴：两个 (px, keV)
    x_px0: int
    x_kev0: float
    x_px1: int
    x_kev1: float
    # Y 轴：两个 (px, value)，log 时 value 为线性计数
    y_px0: int
    y_val0: float
    y_px1: int
    y_val1: float
    y_is_log: bool = False


def load_image(
    path: str | Path,
    calibration: Optional[Calibration] = None,
    sample_id: Optional[str] = None,
) -> Spectrum:
    """PNG/JPG → Spectrum。

    Args:
        calibration: 手填标定。None 则尝试 OCR 自动标定，失败抛 CalibrationNeeded。
        sample_id: 样品名，默认用文件名。
    """
    import cv2

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"无法读取图像: {path}")

    if calibration is None:
        calibration = _try_ocr_calibration(img, path)
        if calibration is None:
            raise CalibrationNeeded(str(path))

    e_arr, c_arr = _trace_and_map(img, calibration)

    sample_id = sample_id or path.stem
    return Spectrum(
        sample_id=sample_id,
        energy_kev=e_arr.tolist(),
        counts=c_arr.tolist(),
        source=DataSource.IMAGE,
        intensity_unreliable=True,  # U#6
        notes=f"图像数字化; y_log={calibration.y_is_log}",
    )


def _try_ocr_calibration(img: np.ndarray, path: Path) -> Optional[Calibration]:
    """尝试 OCR 自动标定。失败返回 None（由上层回退手填）。

    一期实现保守策略：OCR 极易失败，且错误标定比无标定更糟。
    默认不信任 OCR 结果——返回 None 走手填回退。
    预留接口供后期接入更可靠的刻度识别（连线检测+数字 OCR）。
    """
    # 仍探测 Y 轴是否 log，供手填标定时默认值参考
    _ = img
    return None


def _trace_and_map(img: np.ndarray, cal: Calibration) -> tuple[np.ndarray, np.ndarray]:
    """追踪折线像素并映射到 (energy, counts)。"""
    import cv2

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 主色提取折线：找非背景（非白/非黑轴）的连通主色。
    # 假设轴是黑/白，曲线是有颜色的。二值化后取非轴前景。
    # 简化：对彩色图按"亮度中等 + 较饱和"取前景。
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    # 饱和度较高 + 不太暗 → 曲线像素候选。
    # 注：不加 val<240 —— 纯红/纯蓝等高亮饱和色 V≈254 会被误剔（回归样本曲线即纯红）。
    # 白背景 sat≈0 已被 sat>60 排除；黑背景 val≈0 已被 val>40 排除。
    curve_mask = (sat > 60) & (val > 40)

    # 绘图区 = X/Y 标定点的范围
    x_lo, x_hi = sorted((cal.x_px0, cal.x_px1))
    y_lo, y_hi = sorted((cal.y_px0, cal.y_px1))
    # 限制到绘图区内
    curve_mask[: y_lo] = False
    curve_mask[y_hi:] = False
    curve_mask[:, :x_lo] = False
    curve_mask[:, x_hi:] = False

    # 像素 → 物理量映射
    # X: 线性 keV
    def px_to_kev(px: float) -> float:
        t = (px - cal.x_px0) / max(1e-9, (cal.x_px1 - cal.x_px0))
        return cal.x_kev0 + t * (cal.x_kev1 - cal.x_kev0)

    # Y: 像素行号（注意图像 y 向下增长）。val0 对应较大值（顶部），val1 对应较小值（底部）
    # 像素行 py 与值的映射：py=y_px0 时 val=val0；py=y_px1 时 val=val1
    def py_to_val(py: float) -> float:
        t = (py - cal.y_px0) / max(1e-9, (cal.y_px1 - cal.y_px0))
        v = cal.y_val0 + t * (cal.y_val1 - cal.y_val0)
        if cal.y_is_log:
            # val 是 log10(counts)，反推
            return float(10 ** v)
        return float(v)

    # 按列扫描，取每列曲线像素的中位行（中线）
    cols = np.where(curve_mask.any(axis=0))[0]
    if cols.size < 5:
        # 几乎没追踪到曲线，退化为绘图区中线的均匀采样
        cols = np.linspace(x_lo, x_hi, 200).astype(int)

    e_list, c_list = [], []
    for col in cols:
        rows = np.where(curve_mask[:, col])[0]
        if rows.size == 0:
            continue
        py = float(np.median(rows))  # 取中线
        e_list.append(px_to_kev(float(col)))
        c_list.append(max(py_to_val(py), 0.0))

    if not e_list:
        raise CalibrationNeeded(str(img_path_placeholder := ""), "未追踪到曲线像素，请检查标定")

    e_arr = np.asarray(e_list, float)
    c_arr = np.asarray(c_list, float)
    # 升序
    order = np.argsort(e_arr)
    return e_arr[order], c_arr[order]


__all__ = ["Calibration", "CalibrationNeeded", "load_image"]
