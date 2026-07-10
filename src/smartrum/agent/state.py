"""共享状态（U#8 半成功契约 + 断点续跑）。

PocketFlow 的 `shared` 是普通 dict；这里用 Pydantic 包一层做 schema 校验。
每个节点 prep 取字段、post 写回——读写都过校验。
序列化为 state.json 落盘，支持断点续跑与阶段 6 评测回放。

节点"半成功"契约（U#8）：partial 结果必须显式声明下游处理方式，
不留模糊。契约写进下方常量，节点 post 遵守。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from smartrum.models import (
    AnomalyReport,
    AnalysisReport,
    ElementAssignment,
    Interpretation,
    LayerSpec,
    Peak,
    QCInfo,
    QuantResult,
    Spectrum,
    Structure,
)

# U#8 半成功契约：partial 字段的下游行为约定
# - assignments partial → 未归属峰标 unassigned，下游 QC/quant 跳过这些元素（不按 0 计），
#   并在 report.artifact_peaks 或 meta.warnings 列出。
# - quant partial → 缺灵敏度元素只给定性、浓度留空 + note="无灵敏度"。
# - 任何 partial → meta.warnings 追加一条，报告 QC 区可见。
PARTIAL_CONTRACT = {
    "assignments": "unassigned 峰不计入定量；列入未解析峰表",
    "quant": "缺灵敏度元素浓度留空、仅定性；标注 note",
    "general": "partial 结果在 meta.warnings 留痕，QC 区可见",
}


class NodeMeta(BaseModel):
    """每节点执行元数据。"""

    name: str
    elapsed_s: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    n_turns: int = 0  # 决策节点 ReAct 轮数（验收：AssignNode 平均 ≤ 4）
    action: str = "default"
    warnings: list[str] = Field(default_factory=list)
    ok: bool = True


class SharedState(BaseModel):
    """PocketFlow shared dict 的 Pydantic 包装。

    节点 prep(self) 取字段；post(self, prep_res, exec_res) 写回。
    所有读写过 schema 校验，避免 LLM/节点写脏 shared（U#9 隔离基础）。
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # 输入
    sample_id: str = ""
    input_paths: list[str] = Field(default_factory=list)
    detector: str = "sdd"
    quant_form: str = "wt%"
    lod_basis: str = "peak_channel"
    # 图像来源：UI 已用标定数字化好的 Spectrum（绕过 LoadNode 读文件）。
    # 表格来源为 None。LoadNode 消费后置空，避免 state.json 重复序列化大数组。
    preloaded_spectrum: Optional[Spectrum] = None

    # 中间产物
    spectrum: Optional[Spectrum] = None
    baseline: Optional[list[float]] = None
    peaks: list[Peak] = Field(default_factory=list)
    assignments: list[ElementAssignment] = Field(default_factory=list)
    artifact_peaks: list[Peak] = Field(default_factory=list)
    energy_offset: float = 0.0
    quant: list[QuantResult] = Field(default_factory=list)
    qc: Optional[QCInfo] = None
    plot_path: Optional[str] = None
    report: Optional[AnalysisReport] = None
    interpretation: Optional[Interpretation] = None  # LLM 数据解读（InterpretNode 产出）
    structure: Optional[Structure] = None  # FP 物理反演的结构（FPInvertNode 产出，Tier C）
    anomaly: Optional[AnomalyReport] = None  # LLM 异常检测（AnomalyDetectorNode 产出，阶段 9）
    initial_guess: Optional[dict] = None  # LLM 给 FP 的初值 {元素符号: 粗质量分数}（阶段 8）
    declared_layers: Optional[LayerSpec] = None  # 用户声明的层结构（多层 FP，阶段 10）

    # 元数据（U#8 半成功留痕 / 评测回放）
    meta: list[NodeMeta] = Field(default_factory=list)

    # 白名单受控读写键（给 LLM 工具 read_state/write_state 用）
    _WRITABLE_KEYS = {
        "energy_offset",
        "assignments",
        "quant",
        "meta",
    }

    def add_meta(self, m: NodeMeta) -> None:
        self.meta.append(m)

    def warn(self, node: str, msg: str) -> None:
        """追加 warning（半成功留痕）。"""
        if self.meta and self.meta[-1].name == node:
            self.meta[-1].warnings.append(msg)
        else:
            self.add_meta(NodeMeta(name=node, ok=False, warnings=[msg]))

    # —— numpy 视图（计算用）——
    @property
    def baseline_np(self) -> Optional[np.ndarray]:
        return None if self.baseline is None else np.asarray(self.baseline, float)

    def to_json(self) -> str:
        return self.model_dump_json(exclude_none=False)

    @classmethod
    def from_json(cls, s: str) -> "SharedState":
        return cls.model_validate_json(s)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "SharedState":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def to_shared_dict(self) -> dict[str, Any]:
        """给 PocketFlow Flow 用的 plain dict（state 实例放进去）。"""
        return {"state": self}


from smartrum.config import get_settings

__all__ = ["NodeMeta", "PARTIAL_CONTRACT", "SharedState", "get_settings"]
