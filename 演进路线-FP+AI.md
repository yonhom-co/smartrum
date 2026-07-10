# smartrum 演进路线：补 FP+AI（阶段 7–10）

> 依据 `fp+ai.md`（FP 是大脑、AI 是加速器），在现有 10 节点 DAG 上**加法演进**，不重写。
> 主线：补 FP 物理引擎作为 Tier B/C，LLM 从"定归属"降级为"给 FP 初值/约束/解读"，本地跑物理 + 小模型、云端做训练与谱形库。

## 总纲

- **复用为主**：io/baseline/peaks/elements/plotting/qc/report/app/cli/eval/agent 编排全部原样复用（约 80%）。
- **加法为主**：FP 引擎是 `core/fp.py` 新模块 + `FPInvertNode` 新节点；三个 AI 是新节点；LLM 角色降级是现有 `AssignNode` 的重构。
- **可降级**：FP 失败 / 无仪器参数 / 无标样时自动回退 Tier A（现有确定性兜底哲学不变）。
- **分 4 阶段**，每阶段独立交付 + 全量回归。

### DAG 演进示意

```
现状: Load→ImageCalib→Baseline→Detect→Assign→Quant(tier_a)→QC→Render→Interpret→Report

阶段7+: Load→...→Assign→[LayerPredictor→InitialGuess→AnomalyDetector]→FPInvert(tier_b)|Quant(tier_a)→QC→Render→Interpret→Report
```

---

## 阶段 7：FP 物理引擎（单层正向 + 反演）

**目标**：`core/fp.py` + `FPInvertNode`，先单层（不含多层/二次激发），跑通"测峰净计数 → 物理浓度"。

### 新增
- `src/smartrum/core/fp.py`
  - `forward_model(structure, instrument, lines) -> dict[line, intensity]`：给定结构（元素浓度/厚度）+ 仪器参数，算各谱线理论强度。
  - `invert(measured: dict[line, net_counts], elements, instrument, initial_guess) -> Structure`：迭代反演（`scipy.optimize.least_squares`，Levenberg-Marquardt）。
  - 物理量取 `xraylib`（已是依赖）：光致电离截面、荧光产额、线能量/分支比、质量衰减系数。
- `src/smartrum/agent/flows/nodes.py` 增 `FPInvertNode`：取 `state.peaks`（net_counts）+ `state.assignments`（元素/线）+ 仪器参数 → `invert` → 写 `state.quant`(tier_b) + `state.structure`。

### 数据模型
- `models.py` 增：
  - `Structure`：`layers: list[Layer]`（`Layer{elements: dict[str,float], thickness_um: float}`）。
  - `InstrumentParams`：`tube_kv: float`、`primary_filter: str`、`detector_eff: dict`、`incidence_deg/takeoff_deg`。
- `QuantTier` 增 `TIER_B = "tier_b"`（FP 物理反演）。
- `SharedState` 增 `structure: Optional[Structure]`、`instrument: Optional[InstrumentParams]`。

### 路由
- `pipeline.py`：`Assign` 后条件路由——`SMARTRUM_QUANT_TIER=auto` 且仪器参数就绪 → `FPInvert`（tier_b）；否则 → `Quant`（tier_a，现有）。
- `FPInvertNode` 内部失败 → 降级走 `QuantNode`（tier_a），`meta.warnings` 留痕。

### 配置
- `.env` 增 `SMARTRUM_QUANT_TIER`（auto/tier_a/tier_b）、仪器参数字段（或 `data/reference/instrument.json`）。

### 测试 / 验收
- `tests/test_fp.py`：合成已知 `Structure` → `forward_model` → 加噪 → `invert` → 浓度回收（主量 ±2% 以内）。
- 真实样品：FP 浓度 vs Tier A 对比，FP 经吸收校正后更准（尤其重元素基体）。
- 全量 pytest 不回归。

---

## 阶段 8：LLM 角色降级 + Tier 路由 ✅ 已落地（option B / 宪法 v2.1）

> 实现偏离原计划：原计划"LLM 仍做归属"，经宪法 v2.1「首要优先级」（准确性优先）改为
> **LLM 不做归属**、归属全确定性；LLM 仅给 FP 初值。详见宪法原则 I + commit 271c4b8。

**目标**：归属始终由确定性物理给出，LLM 降为"给 FP 初值"；Tier A/C 自动路由。

### 改动（已实现）
- `AssignNode`（重构）：
  - **归属始终由 `E.assign_elements()` 确定性给出**（U#3 假峰剔除 + 全局 offset 校准 + Kα/Kβ 自洽），LLM MUST NOT 产归属。
  - LLM 仅在 `tier_c/auto` + 有 key 时跑 ReAct 产 `initial_guess`（据峰净高粗估质量分数），供 `invert()` 加速收敛；失败则 FP 用等权初值。
  - 删 `_parse_assignments`（LLM 不产归属后死代码）。
- `prompts.py` `ASSIGN_PROMPT` 收窄为只产 `initial_guess`（明令不输出 assignments/energy_offset）。
- `QuantNode`/`FPInvertNode` 路由：`SMARTRUM_QUANT_TIER`（tier_a 经验 / tier_c FP），tier_c 成功直跳 QC、失败降 tier_a；SOP 双变体（`_SOP_FULL`/`_SOP_FP`）。

### 未做 / 延后
- `check_consistency` 升级为 **FP 约束**：未做（仍为可选 LLM 自检工具，未接 FP 反演约束）。
- `tier_b`（标样校准）：未实现，仅 tier_a/tier_c。
- `INTERPRET_PROMPT` 适配 FP 结果：待随阶段 10 垂直应用一起做。

### 测试 / 验收（守宪法 v2.0：不 mock LLM）
- 确定性基线：`test_assign_node_deterministic_authoritative`（无 key 时归属 == `E.assign_elements()`、`initial_guess=None`、非降级）。
- 真实 LLM（gated `SMARTRUM_RUN_LLM_TESTS=1 SMARTRUM_QUANT_TIER=tier_c`）：`test_llm_path_produces_report` 验证 LLM 产 initial_guess、FP 走 tier_c、报告齐全。
- LLM 给错初值时 FP 仍能收敛（鲁棒性）：列为 gated 真实 LLM 验收项。


---

## 阶段 9：三个 AI 节点（LLM 驱动初版 → 后续换本地小模型）

**目标**：`InitialGuess` / `LayerPredictor` / `AnomalyDetector` 三个节点，先 LLM 驱动（零训练成本），后续换嵌入式小模型。

### 新增节点（`nodes.py`，复用 `run_react`，`budget_exempt=True` 同 Interpret）
- `LayerPredictorNode`（LLM ReAct）：谱形特征 → 预测层数（1/2/3）→ FP 从正确层数附近起步。
- `InitialGuessNode`（LLM ReAct）：`inspect_spectrum`/`read_state`/`query_lines` → 预测元素浓度区间 / 常见合金体系 → FP 初值。
- `AnomalyDetectorNode`（LLM + 规则）：样品摆放 / 探测器噪声 / 光源衰减 / 可疑谱形（假金）→ 标记，必要时中止 FP。

### DAG
`Assign → LayerPredictor → InitialGuess → AnomalyDetector → FPInvert → QC → ...`

### 后续（阶段 10+）
- 用阶段 7–9 积累的 FP 反演"物理真值"数据训练小模型（XGBoost / 浅 NN，几百 KB），替换 LLM（本地、离线、可审计），云端只做训练 + 谱形知识库扩展。

### 测试 / 验收
- mock LLM 预测 → FP 收敛轮数 / 准确率提升。
- 复杂样品 FP 收敛速度与稳定性提升。

---

## 阶段 10：多层 / 吸收 / 异常 / 垂直应用

**目标**：Tier C 多层 FP + 垂直场景（贵金属 / 宝石）。

### FP 扩展
- `core/fp.py`：多层（Beer-Lambert 吸收）、二次激发（secondary enhancement）。
- `Structure` 支持多层 `layers: list[Layer]`；反演加正则化 / 先验（多层病态）。

### 垂直应用（报告模板 + Interpret prompt 专用化）
- **贵金属**：K 金类型（黄/红/白）、假金可疑性提示（Re/W/Sb/Ge/Bi 模式）、铸造 vs 电铸工艺。
- **宝石**：天然/合成分类、产地聚类（缅甸/泰国/莫桑比克红宝等）、处理识别（扩散 Ti/注胶 Pb,Ba/辐照 Ce/HPHT 钻 Ni,Co）。
- `report/templates/` 增垂直模板；`prompts.py` 增垂直 Interpret prompt。

### 嵌入式小模型
- 阶段 9 的 LLM 节点逐步替换为本地小模型（KB–MB 级权重），云端训练后下发。

### 测试 / 验收
- 多层合成样品：正确分层 + 浓度回收。
- 垂直场景回归：假金提示准确率、K 金类型识别准确率。

---

## 跨阶段事项

| 维度 | 改动 |
|---|---|
| 数据模型 | 加 `Structure`/`InstrumentParams`；`QuantTier` 增 B/C；`SharedState` 加 `structure`/`instrument` |
| 报告 | 加 FP/层数/吸收说明段；垂直场景专用模板 |
| eval | 增 FP 回收率 / 收敛轮数 / 与 Tier A 对比指标 |
| 配置 | `SMARTRUM_QUANT_TIER`、仪器参数 |
| 文档 | 更新 README / 开发计划 / 软著（阶段 7 起每个交付更新） |
| 风险 | FP 物理正确性（需标样验证）；多层反演病态（正则化/先验）；xraylib 数据适用范围 |

## 风险与对策
- **FP 物理正确性**：阶段 7 必须用合成数据 + 标样交叉验证，不依赖单一回收测试。
- **多层反演病态**：阶段 10 加先验（层数由 LayerPredictor 给）+ 正则化 + 不确定度输出。
- **LLM 给错初值**：FP 必须能从坏初值收敛（鲁棒性测试），初值只是加速不是依赖。
- **xraylib 适用范围**：低能/超重元素边界情形需核对。

## 起步建议
阶段 7 单层 FP 引擎是**唯一硬骨头**（真实物理软件），但它是独立模块 + 新节点，不阻塞现有任何功能。建议先做阶段 7 的 `forward_model` + 合成数据 `invert`（不接 DAG），跑通物理正确性，再接 `FPInvertNode` 进 DAG。
