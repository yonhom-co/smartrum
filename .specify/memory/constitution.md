<!--
Sync Impact Report
- Version change: 2.0.0 -> 2.1.0（MINOR）
- Bump rationale: 原则 I 归属条款改为"始终确定性"（反映已落地的 AssignNode 重构）+ 原则 II 新增 SOP tier_c 合法变体条款。
- Modified principles: I（归属始终由 E.assign_elements() 确定性给出；LLM 仅 initial_guess，不产归属）、II（SOP 双变体：tier_a 含 Quant / tier_c 跳 Quant）
- Added sections: 无
- Removed sections: 无
- Templates requiring updates:
  - .specify/templates/plan-template.md - ✅ 无需改动（Constitution Check 门禁动态读取本宪法）
  - .specify/templates/spec-template.md - ✅ 无需改动（通用，无宪法专属必填节）
  - .specify/templates/tasks-template.md - ✅ 无需改动（通用任务分类）
  - .specify/templates/commands/ - ⚠ 目录不存在，跳过
- Follow-up TODOs: 无（fake_react mock 测试已于 v2.0.0 移除；v2.1.0 的 AssignNode 重构已配套 test_assign_node_deterministic_authoritative）。
-->

# smartrum Constitution

## 首要优先级

**检测数据（能量轴标定、谱图、峰位）与分析结论（元素归属、定量、质控）的准确性是本项目最高优先级，先于任何大模型增强。** 大模型的优点（语义解读、加速收敛、异常提示）MUST 只在确定性结果已验证正确的基础上发挥增强作用，MUST NOT 替代正确性本身。

- 数据正确性（能量轴、寻峰、本底）由 `core/` 确定性算法给定（SNIP 本底、scipy 寻峰、`io/image.py` 标定数学），LLM 不得改写。
- 结论正确性（归属、定量）以 `core/elements.py` 谱线物理 + `core/fp.py` 数值反演为准；LLM 仅提供初值/解读/提示。
- LLM 输出与 xraylib 谱线能量、scipy 寻峰、FP 物理约束冲突时，MUST 以确定性结果为准，并记 warning。

> 本节为最高条款，与下述任何原则冲突时以本节为准。

## Core Principles

### I. 确定性内核优先 (Deterministic Core First)

`src/smartrum/core/` 是与 LLM 无关的确定性物理/分析内核（SNIP 本底、scipy 寻峰、xraylib 归属、层级定量、质控、FP 正向/反演）。任何 LLM 不可用或预算耗尽时，系统 MUST 能退化到该内核完成 M1 全流程。

- 领域计算 MUST 实现在 `core/`，不得在 `agent/` 节点内重写物理逻辑；节点仅负责编排与决策。
- FP 物理引擎（`core/fp.py`）的 forward_model 与 invert MUST 由合成结构回收测试守卫（`tests/test_fp.py::test_invert_recovers_composition` 等），反演误差 ≤ ±0.02（无噪）/ ±0.05（+5% 噪声）。
- xraylib 装失败时 MUST 退化为静态 `lines.json`，不得阻塞内核。
- LLM 角色限定为：FP 反演初值加速（`initial_guess`）、解读（Interpret）、异常提示（Anomaly）、图像标定辅助（ImageCalib）；MUST NOT 产出或修改归属结论。
- 归属始终由 `E.assign_elements()` 确定性给出（U#3 假峰剔除 `_strip_artifacts` + 全局 offset 校准 + Kα/Kβ 自洽 `_check_consistency`）；LLM 仅在 tier_c/auto + 有 key 时提供 `initial_guess` 供 `invert()` 加速收敛，反演结果由 least_squares + 物理约束（softmax 归一、非负、和为 1）给出，LLM 初值不收敛时由优化器自行求解。

**Rationale**: 检测数据与结论的准确性是项目最高优先级（见「首要优先级」）；数值正确性 MUST 可独立验证，LLM 只在已验证正确的基础上锦上添花，MUST NOT 依赖其概率性输出下结论。

### II. DAG 编排，节点内 ReAct，演化靠加节点而非换架构

Agent 编排基于 PocketFlow DAG（`agent/flows/pipeline.py::build_flow`）+ 节点内 ReAct 工具循环（`agent/react.py::run_react`）。系统演化 MUST 通过新增/调整 DAG 节点实现，MUST NOT 引入自进化 harness，MUST NOT 让 LLM 运行时改写编排拓扑。

- 每个节点 MUST 遵循 prep/exec/post 三段式（继承 `pocketflow.Node`），`post` 追加 `NodeMeta(name, ok, action, warnings)` 并返回 action 串用于条件路由。
- DAG 节点顺序即 SOP，MUST 不可被 LLM 改动；SOP 有两个合法变体：tier_a（含 Quant）与 tier_c（FP 成功直跳 QC、跳过 Quant），`eval.py` 断言运行轨迹匹配 `_SOP_FULL` 或 `_SOP_FP` 其一。
- 新增节点流程：`nodes.py` 加类 -> `pipeline.py` 用 `>>`/`- "action" >>` 接线 -> 同步更新 `eval.py::_SOP` -> 决策节点在 `prompts.py` 加 prompt。
- 禁止：自进化/元编程式 harness、LLM 运行时改 DAG、绕过节点直接串联 core 函数做编排。

**Rationale**: 编排确定性 = 分析流程可复现、可评测、可归因；换框架的收益不抵 SOP 失控与回归成本。

### III. 降级而非崩溃 (Degrade, Don't Crash)

面对 LLM 失败、预算耗尽、解析异常、物理反演失败，系统 MUST 降级到确定性路径并记录 warning，MUST NOT 抛未捕获异常中断整条分析。

- Agent 工具 MUST 永不 raise：`execute_tool` 捕获异常返回 `{ok: false, error}`（`tools.py`），给 LLM 自纠机会。
- 决策节点（Assign/ImageCalib/Interpret/Anomaly/FPInvert）MUST 在 ReAct 不收敛或 LLM API 异常时回退到 `core/` 确定性函数，置 `degraded=True`。
- `FPInvertNode` 反演抛异常或无测峰 MUST 降级 tier_a 并附 warning `"FP 失败: {e}"`，不得中断。
- 警告 MUST 经 `NodeMeta.warnings` / `SharedState.warn()` 流转（UI 轨迹表 + 报告 QC 节），MUST NOT 使用 `logging` 模块。

**Rationale**: 单样品失败不应拖垮批量；降级路径保证"无 API key 也能跑通 M1"的交付承诺。

### IV. 确定性可测，LLM 不 mock (Deterministic-Testable, No LLM Mocking)

测试默认零 LLM、可复现；LLM 不可用时直接返回确定性结论，MUST NOT 用 mock 假造 LLM 输出。

- 默认测试 MUST 不依赖 LLM key：`det` fixture 强制 `llm_api_key=""` + `quant_tier="tier_a"`，并同时 patch `config` 与 `agent.state` 两处 `get_settings`（节点按名查）；此时决策节点 MUST 直接走确定性路径返回结论，不得因缺 key 报错或挂起。
- `test_deterministic_run_stable_across_5_runs` MUST 保持通过（5 次量化逐位一致）。
- MUST NOT 用 `monkeypatch` 注入合成 `ReactOutcome` 等 mock 手段假造 LLM 行为--mock 出的 LLM 路径既不反映真实模型，又给虚假信心；LLM 决策分支的解析/降级/meta 仅在真实 LLM 测试中验证。
- 真实 LLM 测试 MUST 经 `@pytest.mark.skipif(not SMARTRUM_RUN_LLM_TESTS)` 门禁，需真实 `DEEPSEEK_API_KEY`。
- 运行时 LLM 不可用（无 key / API 异常 / 预算耗尽）MUST 直接降级返回确定性结论（见原则 III），MUST NOT 以任何 mock/占位 LLM 顶替。
- `smartrum eval --n N` MUST 断言每次跑完整 SOP、不跳 QC、报告字段齐全，写 `outputs/eval.json`。

**Rationale**: 确定性是可复现评测的前提；LLM 不可用即返回确定性结论，不靠 mock 假造--mock 给的是虚假信心，真实 LLM 行为只能用真实 key 验证。

### V. token 预算即治理 (Token Budget as Governance)

LLM 成本是显式、可观测、可中止的系统约束，跨节点共享一份会话预算。

- `ReactCtx`（`react.py`）MUST 在单次 `run_one` 内跨所有决策节点累计 `spent`；超 `budget_tokens` 时 MUST 立即降级返回，MUST NOT 再调用 LLM。
- 预算检查 MUST 前置（调用前预估 in+out）+ 后置（实际累加）；`budget_exempt=True` 节点（Interpret/Anomaly）跳过门禁但仍计入展示。
- UI 侧栏 MUST 显示每次 token in/out、ReAct 轮数、费用估算（¥）、预算用量百分比。
- 默认预算 50k tokens/次分析（`config.py`）；超限 MUST 降级为确定性归属而非静默续费。

**Rationale**: 无成本治理的 LLM agent 不可交付；预算门禁把"可能烧钱"变成"确定性止损"。

## 代码质量与工程约束

- **语言/构建**：Python ≥ 3.12；`uv` 管理依赖与 `.venv`（不污染系统/base）；`hatchling` 打包；`uv.lock` 入库。
- **风格**：ruff `line-length = 100`、`target-version = py312`；所有模块 `from __future__ import annotations`，用内置泛型 `list[X]`/`dict[K,V]`（非 `List`/`Dict`）；函数签名完整类型标注。
- **模型**：所有领域模型用 Pydantic v2（`models.py`），`arbitrary_types_allowed=True`；`Spectrum.model_post_init` 校验 energy/counts 等长。
- **命名**：模块小写短名（`fp.py`/`qc.py`）；节点类 PascalCase + `Node` 后缀；私有函数 `_` 前缀；常量 UPPER_SNAKE。
- **文档**：模块/函数 docstring 用中文写领域语义 + v1 限制 + 降级策略；领域风险用 `U#N` 标签内联标注并交叉引用 `开发计划.md` 风险清单。
- **报告生成**：`render_html` MUST `autoescape=True`（"可能<LOD" 等含 `<`）；CJK 字体走 `fonts/build_subset.py` 子集化（目标 <2MB，>2000KB 告警）；分发前 MUST 将 Arial Unicode 换为 Noto Sans CJK SC（OFL）--当前 macOS 系统字体仅为开发期过渡。macOS pango segfault 在测试中 MUST 用子进程隔离（`tests/_pdf.py::isolated_render_pdf`）规避，`conftest.py` 开 `faulthandler`。
- **状态序列化**：`preloaded_spectrum` 消费后置空避免大数组入 state.json；`SharedState.save/load` 支持检查点与 eval 重放。

## 开发流程与 UX 一致性

- **开发循环**：`uv sync` -> `uv run pytest` -> `uv run streamlit run src/smartrum/app/streamlit_app.py`；CLI 走 `smartrum analyze/serve/eval`。
- **分支**：每功能独立分支；任务粒度提交；`outputs/` 入 gitignore。
- **UX 一致性**：样品表单的 quant_form（wt%/at%/ppm/oxide_wt%）、探测器（SDD/Si-PIN）、LOD 基准 MUST 贯穿 quant/QC/报告表头，MUST NOT 在某层丢失或重新默认。
- **图像输入**：4 点标定（2 X 轴 + 2 Y 轴，支持对数 Y）；数字化谱 MUST 置 `intensity_unreliable=True`，该标志 MUST 传播到定量（降级半定量）与报告，MUST NOT 在某节点清除。
- **流式 UI**：分析 MUST 经 worker 线程 + 队列（`on_event` 回调 `text/tool_use/tool_result/done/error`），主线程 0.5s 轮询渲染；`preloaded_spectrum` 路径让 UI 标定后的谱直送 `run_one`，`LoadNode` 直接采纳并置空。
- **质量门禁（发布前）**：`uv run pytest` 全绿；`smartrum eval --n 5` 的 `all_sop_complete`/`all_report_complete`/`no_qc_skipped` 为真；e2e 断言主元素（Fe/Ca）与 quant_sum≈100%。

## Governance

- 本宪法是 smartrum 开发实践的最高约束，优先于个人偏好与历史惯性；所有 PR/评审 MUST 核查合规。
- 「首要优先级」节为最高条款：检测数据与结论准确性先于 LLM 增强，任何原则与之冲突时以之为准。
- 修订 MUST 留文档、说明迁移计划，并按 semver 升版本：MAJOR=原则删除/重定义，MINOR=新增原则/实质扩展，PATCH=措辞/澄清。
- 路线图见 `开发计划.md`，需求见 `prd.md`，报告模板字段白名单见 `src/smartrum/report/README.md`；运行期开发指引以本宪法 + 上述文档为准。
- 合规由代码强制：`eval.py` 断言 SOP 完整性，`test_agent.py`/`test_fp.py` 守护不变量；新增/移除原则 MUST 同步增删对应回归测试。

**Version**: 2.1.0 | **Ratified**: 2026-07-10 | **Last Amended**: 2026-07-10
