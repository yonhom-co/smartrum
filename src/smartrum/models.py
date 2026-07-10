"""数据模型（Pydantic v2）。

光谱分析全流程的传递对象。设计原则：
- 数值数组用 list[float] 持有（JSON 可序列化），计算时转 numpy。
- 每个领域对象只含该阶段产出，不耦合上下游。

U# 标注对应 开发计划.md「领域风险清单」。
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# --------------------------------------------------------------------------- #
# 枚举与轻量类型
# --------------------------------------------------------------------------- #
class DataSource(str, Enum):
    TABULAR = "tabular"  # xlsx/xls/csv
    IMAGE = "image"  # png/jpg


class Confidence(str, Enum):
    CONFIRMED = "confirmed"
    TENTATIVE = "tentative"
    UNASSIGNED = "unassigned"
    ARTIFACT = "artifact"  # 假峰（pile-up/escape/散射），U#3


class QuantTier(str, Enum):
    TIER_A = "tier_a"  # 无标样半定量（经验灵敏度归一）
    TIER_B = "tier_b"  # 有标样校准
    TIER_C = "tier_c"  # FP 物理反演（无标样，物理建模）


class ConcentrationForm(str, Enum):
    """U#4：含量单位形态。"""

    WT_PCT = "wt%"  # 重量百分比
    AT_PCT = "at%"  # 原子百分比
    PPM = "ppm"
    OXIDE_WT_PCT = "oxide_wt%"  # 氧化物重量百分比（如 Fe2O3%）


class DetectorType(str, Enum):
    """U#7：探测器类型，决定效率曲线。"""

    SDD = "sdd"  # 硅漂移探测器
    SI_PIN = "si_pin"


class LodBasis(str, Enum):
    """U#2：LOD 中本底 B 的取法口径。"""

    PEAK_CHANNEL = "peak_channel"  # 仅峰中心道本底计数
    FWHM_WINDOW = "fwhm_window"  # 峰±FWHM 窗内本底积分


# --------------------------------------------------------------------------- #
# 光谱
# --------------------------------------------------------------------------- #
class Spectrum(BaseModel):
    """一条光谱。Energy/counts 对齐、等间距（来自仪器或重采样后）。"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    sample_id: str
    energy_kev: list[float]  # 单位 keV，升序、等间距
    counts: list[float]
    unit: str = "Events"
    source: DataSource = DataSource.TABULAR
    n_channels: int = Field(default=0)

    # U#1：能量轴是否未经标定/可信度存疑（仪器 gain 可能错配）
    energy_uncalibrated: bool = False
    # U#6：图像来源强度不可靠（折线粗细/抗锯齿致 ±20%+）
    intensity_unreliable: bool = False

    # 元数据
    energy_offset: Optional[float] = None  # 通道→能量截距
    energy_gain: Optional[float] = None  # 通道→能量斜率 (keV/ch)
    notes: str = ""

    @field_validator("energy_kev", "counts")
    @classmethod
    def _nonempty(cls, v: list[float]) -> list[float]:
        if not v:
            raise ValueError("energy_kev/counts 不能为空")
        return v

    def model_post_init(self, __context) -> None:
        if self.n_channels == 0:
            object.__setattr__(self, "n_channels", len(self.energy_kev))
        if len(self.energy_kev) != len(self.counts):
            raise ValueError(
                f"energy_kev({len(self.energy_kev)}) 与 counts({len(self.counts)}) 长度不一致"
            )

    # —— numpy 视图（计算用，不入序列化）——
    @property
    def energy_np(self) -> np.ndarray:
        return np.asarray(self.energy_kev, dtype=float)

    @property
    def counts_np(self) -> np.ndarray:
        return np.asarray(self.counts, dtype=float)

    @property
    def channel_step(self) -> float:
        """等间距假设下的通道步长（keV/ch）。"""
        e = self.energy_np
        return float(np.median(np.diff(e)))

    def energy_range(self) -> tuple[float, float]:
        e = self.energy_np
        return float(e[0]), float(e[-1])


# --------------------------------------------------------------------------- #
# 峰
# --------------------------------------------------------------------------- #
class Peak(BaseModel):
    """识别出的一个谱峰。"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: int  # 在 spectrum.counts 中的中心通道下标
    center_kev: float
    height: float  # 净谱峰高（本底扣除后）
    fwhm_kev: float
    area: float  # 高斯积分面积
    net_counts: float  # 净计数（峰积分 - 本底）
    snr: float  # height / local_noise_std
    local_noise_std: float
    confidence: Confidence = Confidence.UNASSIGNED  # 归属后填充


# --------------------------------------------------------------------------- #
# 元素归属
# --------------------------------------------------------------------------- #
class ElementAssignment(BaseModel):
    """一个峰的元素归属结果。多解时取最优。"""

    peak_idx: int  # 对应 Peak.index
    element: str  # 元素符号，如 "Fe"；未归属为 ""
    line: str = ""  # 谱线，如 "Ka1"/"Kb1"/"La1"
    theoretical_kev: float = 0.0
    delta_kev: float = 0.0  # 实测峰位 - 理论能量
    confidence: Confidence = Confidence.UNASSIGNED
    consistency_ok: bool = True  # Kα/Kβ 自洽性等
    note: str = ""


# --------------------------------------------------------------------------- #
# 定量
# --------------------------------------------------------------------------- #
class QuantResult(BaseModel):
    """单元素定量结果。"""

    element: str
    concentration: float
    form: ConcentrationForm = ConcentrationForm.WT_PCT
    tier: QuantTier = QuantTier.TIER_A
    net_counts: float = 0.0
    sensitivity: float = 0.0  # S_i
    detected: bool = True  # False 表示 <LOD
    note: str = ""
    layer_idx: Optional[int] = None  # 多层标层（0=顶；None=单层/bulk）


# --------------------------------------------------------------------------- #
# 质控
# --------------------------------------------------------------------------- #
class QCElement(BaseModel):
    element: str
    lod: float  # 检出限，与浓度同单位
    confidence: float  # [0,1]
    detected: bool
    lod_basis: LodBasis
    note: str = ""


class QCInfo(BaseModel):
    elements: list[QCElement] = Field(default_factory=list)
    overall_confidence: float = 0.0
    calibration_note: str = ""  # 标定/口径说明
    detector: DetectorType = DetectorType.SDD
    lod_basis: LodBasis = LodBasis.PEAK_CHANNEL


# --------------------------------------------------------------------------- #
# FP 物理反演（阶段 7）：结构 + 仪器
# --------------------------------------------------------------------------- #
class Layer(BaseModel):
    """单层：元素质量分数 + 厚度。thickness_um=0 表示体相（bulk）。"""

    composition: dict[str, float] = Field(default_factory=dict)  # 元素符号 → 质量分数（和≈1）
    thickness_um: float = 0.0


class Structure(BaseModel):
    """样品结构（层列表，顶到底）。v1 仅用单层 bulk。"""

    layers: list[Layer] = Field(default_factory=list)


class InstrumentParams(BaseModel):
    """XRF 仪器参数（FP 正向/反演用）。"""

    tube_kv: float = 50.0  # 管电压 kV
    anode: str = "Rh"  # 靶材（特征线，v1 仅连续谱）
    incidence_deg: float = 45.0  # 入射角（相对样品表面）
    takeoff_deg: float = 45.0  # 出射角
    detector_eff: Optional[dict] = None  # 探测器效率曲线（v1 省略=全局系数）


class LayerSpec(BaseModel):
    """用户声明的层结构（多层 FP 反演输入，阶段 10）。

    n_layers + 每层元素归属（哪些检出元素属哪层，顶->底）。反演时每层元素集固定，
    只拟合各层质量分数 + 顶层/中间层厚度（基底半无限）。
    """

    n_layers: int = 1  # 1/2/3
    layer_elements: list[list[str]] = Field(default_factory=list)  # 顶->底，每层元素符号列表

    @field_validator("n_layers")
    @classmethod
    def _n_layers_range(cls, v: int) -> int:
        if v not in (1, 2, 3):
            raise ValueError("n_layers 必须 1/2/3")
        return v

    @model_validator(mode="after")
    def _check_layer_elements(self) -> "LayerSpec":
        if self.layer_elements and len(self.layer_elements) != self.n_layers:
            raise ValueError(
                f"layer_elements 长度({len(self.layer_elements)}) != n_layers({self.n_layers})"
            )
        return self


# --------------------------------------------------------------------------- #
# 样品信息与报告
# --------------------------------------------------------------------------- #
class SampleInfo(BaseModel):
    sample_id: str
    source: DataSource = DataSource.TABULAR
    input_paths: list[str] = Field(default_factory=list)
    detector: DetectorType = DetectorType.SDD
    quant_form: ConcentrationForm = ConcentrationForm.WT_PCT
    notes: str = ""


class Interpretation(BaseModel):
    """LLM 对分析结果的数据解读与见解（报告末尾段落）。

    由 InterpretNode 调 LLM 产出；无 API key / 预算超限 / 解析失败时为 None（节略去）。
    """

    overview: str = ""  # 总体解读（一段 prose）
    findings: list[str] = Field(default_factory=list)  # 关键发现
    anomalies: list[str] = Field(default_factory=list)  # 异常 / 注意事项
    degraded: bool = False  # 降级标记
    note: str = ""  # 降级原因等


class AnomalyReport(BaseModel):
    """LLM 异常检测结果（AnomalyDetectorNode 产出，阶段 9）。

    检测摆放不良/探测器噪声/光源衰减/可疑谱形（假金 Re/W/Sb/Ge/Bi 等）。
    无 API key → None（跳过）；high severity → meta 警告（默认不阻塞下游）。
    """

    anomalies: list[str] = Field(default_factory=list)
    severity: str = "low"  # low / medium / high
    recommendation: str = "continue"  # continue / caution / abort
    degraded: bool = False
    note: str = ""


class AnalysisReport(BaseModel):
    """全流程产物，聚合下游报告所需全部信息。"""

    sample: SampleInfo
    spectrum: Spectrum
    baseline: Optional[list[float]] = None
    peaks: list[Peak] = Field(default_factory=list)
    assignments: list[ElementAssignment] = Field(default_factory=list)
    quant: list[QuantResult] = Field(default_factory=list)
    qc: Optional[QCInfo] = None
    artifact_peaks: list[Peak] = Field(default_factory=list)  # U#3：剔除的假峰
    plot_path: Optional[str] = None
    interpretation: Optional[Interpretation] = None  # LLM 数据解读（报告末尾）
    structure: Optional[Structure] = None  # FP 反演结构（多层时 layers>1，阶段 10）
    created_at: str = ""  # 由调用方填（脚本内不依赖 now()）


__all__ = [
    "AnalysisReport",
    "AnomalyReport",
    "ConcentrationForm",
    "Confidence",
    "DataSource",
    "DetectorType",
    "ElementAssignment",
    "InstrumentParams",
    "Interpretation",
    "Layer",
    "LayerSpec",
    "LodBasis",
    "Peak",
    "QCElement",
    "QCInfo",
    "QuantResult",
    "QuantTier",
    "SampleInfo",
    "Spectrum",
    "Structure",
]
