# Implementation Plan: 多层 FP 反演（分层样品定量）

**Branch**: `feat/multi-layer-fp` | **Date**: 2026-07-10 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/001-multi-layer-fp/spec.md`

## Summary

扩展现有 FP 引擎（`core/fp.py` 单层 bulk）支持多层（≤3）物理反演：正向建模用 Beer-Lambert 层间吸收（仅一次激发，v1），反演拟合各层成分 + 顶层/中间层厚度（基底半无限）。用户声明层数 + 每层元素归属，使反演良态。`FPInvertNode` 扩展处理多层；失败降级单层。报告呈现各层成分 + 厚度。合成多层回收测试守护物理正确性，单层路径不回归。

## Technical Context

- **Language/Version**: Python ≥ 3.12
- **Primary Dependencies**: numpy、scipy（least_squares/quad，已有）、xraylib（谱线/截面，已有）、pydantic v2、PocketFlow、Streamlit、WeasyPrint
- **Storage**: state.json（SharedState 往返，已有）
- **Testing**: pytest（确定性 + gated 真实 LLM，已有）
- **Target Platform**: 离线桌面/批处理（macOS/Linux）
- **Project Type**: library + CLI + UI（现有）
- **Performance Goals**: 无硬性耗时目标（离线、正确性优先，Q4）；多层反演 MUST 可完成且可中断
- **Constraints**: 准确性优先（宪法首要优先级）；v1 仅 primary 激发（Q1）；层数用户声明（Q2）；基底半无限；≤3 层；不 mock LLM（宪法 IV）；不回归单层（FR-006）
- **Scale/Scope**: 单样品批处理；v1 双层 MVP + 三层扩展

**NEEDS CLARIFICATION（Phase 0 解决，见 research.md）**:
- 多层正向模型的 Beer-Lambert 层间吸收公式（入射 + 出射衰减）
- 多层反演的病态处理（正则化 / 先验 / Bounds）
- 每层元素归属的输入契约（用户如何声明哪些元素属哪层）
- 多层失败降级策略（渐进 vs 直降单层）

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

- **首要优先级** ✅: 多层 FP 结论（成分/厚度/层数）以物理反演 + 用户输入为准；LLM 不定层数/成分（FR-007）。AI 若给初值仅作先验。
- **I 确定性内核** ✅: 多层 forward/invert 实现在 `core/fp.py`（确定性，无 LLM）；合成多层回收测试守卫（FR-005，对齐既有 test_fp.py 模式）。
- **II DAG 加节点** ✅: 多层是 `FPInvertNode` 能力扩展（非新 DAG 步骤）；SOP 不变（tier_c/tier_a 路由不变）；无新节点 -> eval `_SOP` 不变。
- **III 降级不崩** ✅: 多层反演失败/病态/信息不足 -> 降级单层 tier_c -> tier_a，warning 留痕（FR-004）。
- **IV 确定性可测·不 mock** ✅: 合成回收 + 降级测试确定性可测；LLM 路径 gated 真实测试；不 mock。
- **V token 预算** ✅: 多层层数决策不引入额外 LLM 调用（SC-006）；LLM 仅可能给初值（沿用现有预算）。

无违例。Re-check（Phase 1 后）：data-model/contracts 设计未引入 LLM 决策、未改 DAG 拓扑、降级路径明确 -- 仍通过。

## Project Structure

### Documentation (this feature)

```text
specs/001-multi-layer-fp/
├── plan.md              # 本文件
├── research.md          # Phase 0：多层 FP 物理/反演/输入设计决策
├── data-model.md        # Phase 1：Layer/Structure/LayerSpec/QuantResult 扩展
├── contracts/contracts.md  # Phase 1：core/fp 函数契约 + CLI/UI 层输入 + 报告字段
└── quickstart.md        # Phase 1：验证场景（合成回收/真实定性/降级/回归）
```

### Source Code (repository root)

```text
src/smartrum/
├─ core/fp.py            # 扩展：forward_model_multilayer + invert_multilayer（保留单层函数）
├─ agent/flows/nodes.py  # FPInvertNode 扩展：读 layer-spec，多层路由 + 降级
├─ agent/state.py        # SharedState 增 declared_layers（LayerSpec）
├─ models.py             # LayerSpec（新）；QuantResult 增 layer_idx（按需）
├─ report/context.py + templates/  # 多层字段（各层成分+厚度+层数+降级状态）
├─ app/streamlit_app.py  # UI：层数声明 + 每层元素输入
└─ cli.py                # CLI：--layers 层规格参数
tests/
├─ test_fp.py            # 增多层合成回收测试（2层/3层 + 降级 + 回归）
└─ test_agent.py         # 增 FPInvertNode 多层路由 + 降级测试
```

**Structure Decision**: 加法演进 -- 扩展 `core/fp.py`（新增多层函数，保留单层）+ `FPInvertNode`（扩展 exec），不重写既有单层路径（FR-006 不回归）。无新 DAG 节点（多层是 FPInvert 内能力，非新步骤）。

## Complexity Tracking

| Violation | Why Needed | Simpler Alternative Rejected Because |
|-----------|------------|-------------------------------------|
| 多层反演病态需正则化/先验 | 多层未知数（每层成分 + 厚度）多于测线数，欠定 | 纯最小二乘无约束会发散/多解；需 Bounds + 元素归属先验 + 厚度范围约束 |
| 用户需声明每层元素归属 | 仅声明层数则元素-层分配组合爆炸（k^n），反演不可解 | count-only 反演不可良态；元素归属先验是多层 FP 标准做法 |
