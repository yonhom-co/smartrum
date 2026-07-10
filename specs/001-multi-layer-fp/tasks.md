# Tasks: 多层 FP 反演（分层样品定量）

**Input**: Design documents from `/specs/001-multi-layer-fp/`（spec.md + plan.md + research.md + data-model.md + contracts/contracts.md + quickstart.md）

**Prerequisites**: plan.md（含 Constitution Check 通过）、data-model.md、contracts/contracts.md、research.md（4 决议）、quickstart.md

**Tests**: 含测试任务--宪法 v2.1 原则 IV（确定性可测·不 mock LLM）+ spec FR-005（合成回收测试）强制。多层测试全确定性（无 LLM），CI 全跑；LLM initial_guess 路径仍 gated 真实测试（不在多层核心测试内）。

**Organization**: 按用户故事分组（spec.md US1/US2/US3）。US1（双层）为 MVP，US2（三层）扩展，US3（层数估计）v1 defer。

## Format: `[ID] [P?] [Story?] Description`

- **[P]**: 可并行（不同文件、无未完成依赖）
- **[Story]**: 所属用户故事（US1/US2/US3）；Setup/Foundational/Polish 无
- 含确切文件路径

## Path Conventions

- 单项目：`src/`、`tests/` 在仓库根（既有结构，加法演进）。

## Phase 1: Setup（项目初始化）

**Purpose**: 既有项目，确认多层 FP 无新依赖、分支就绪。

- [x] T001 [P] 核对 `pyproject.toml` 依赖（scipy.optimize.least_squares/quad、xraylib、pydantic v2 已有，多层无新依赖）；确认分支 `feat/multi-layer-fp` 已从 main 切、plan 全套已提交（c902fc1）

---

## Phase 2: Foundational（阻塞前置，所有用户故事依赖）

**Purpose**: 多层 FP 引擎 + 输入基础设施。MUST 完成后用户故事才能开始。

**⚠️ CRITICAL**: 无此阶段，US1/US2 无法实现。

- [x] T002 [P] 新增 `LayerSpec` 模型（`n_layers: int` 1-3 + `layer_elements: list[list[str]]` 顶->底 + 校验 `n_layers==len(layer_elements)`、元素并集⊆检出元素）在 `src/smartrum/models.py`
- [x] T003 [P] `SharedState` 增 `declared_layers: Optional[LayerSpec] = None` 在 `src/smartrum/agent/state.py`
- [x] T004 实现 `forward_model_multilayer(structure, instrument, lines)` -- Beer-Lambert 多层（每层 Sherman 积分 × 入射/出射衰减 exp，层间求和），复用 `primary_flux`/`production_crosssection`/`mass_attenuation`；单层等价既有 `forward_model`（保回归）在 `src/smartrum/core/fp.py`（research.md §1）
- [x] T005 实现 `invert_multilayer(measured, layer_elements, instrument, *, initial_guess, thickness_bounds=(0.01,50.0))` -- `least_squares` TRF 有界，每层 softmax 成分 + 顶层/中间层厚度（基底半无限不拟合），元素归属先验良态化；保留单层 `invert` 在 `src/smartrum/core/fp.py`（依赖 T004；research.md §2）
- [x] T006 `--layers` 参数解析为 `LayerSpec`（`"Au|Cu"` / `"Au,Pt|Cu,Fe"` 格式，元素符号大写规范化，未检出元素告警），写入 `state.declared_layers` 在 `src/smartrum/cli.py`（依赖 T002；contracts.md §2）

**Checkpoint**: 多层 forward/invert 引擎 + LayerSpec + CLI 输入就绪；用户故事实现可开始。

---

## Phase 3: User Story 1 - 双层样品分析（Priority: P1）🎯 MVP

**Goal**: 双层（镀层+基底）反演，恢复镀层厚度 + 各层成分；失败降级单层。
**Independent Test**: 合成双层样品（Au 0.5μm + Cu）正演 -> 反演 -> 回收厚度/成分在容差（SC-001/002）。

### Tests for User Story 1（确定性，CI）

- [x] T007 [US1] 双层合成回收测试：`forward_model_multilayer`（Au 0.5μm + Cu 半无限）-> `invert_multilayer` -> 回收厚度（无噪±20%、+5%噪声±30%）+ 各层成分（无噪±0.05、+5%噪声±0.08）在 `tests/test_fp.py`（依赖 T004/T005；守 SC-001/002）

### Implementation for User Story 1

- [x] T008 [US1] `FPInvertNode.exec` 扩展：读 `state.declared_layers`，`n_layers>1` 调 `invert_multilayer` 产 `Structure` 多层 + `QuantResult[]`（带 `layer_idx`）；失败/病态降级单层 `invert` -> tier_a，`NodeMeta.warnings` 留降级原因；SOP 不变（action tier_c/tier_a 不变）在 `src/smartrum/agent/flows/nodes.py`（依赖 T003/T005；contracts.md §5；守 FR-004/SC-004）
- [x] T009 [P] [US1] 报告多层字段：`context.build()` 增 `structure.layers[]`（各层成分+厚度+层数+降级状态）；`default.html.j2` 条件渲染层结构节（`n_layers==1` 不显示，保回归）在 `src/smartrum/report/context.py` + `src/smartrum/report/templates/default.html.j2`（依赖 T002；contracts.md §4；守 FR-003）
- [x] T010 [P] [US1] UI 双层输入：层数选 2 + 每层元素多选（从检出元素）-> `LayerSpec` -> `run_one(declared_layers=...)`；结果区按层呈现定量+厚度在 `src/smartrum/app/streamlit_app.py`（依赖 T002/T008；contracts.md §3）
- [x] T011 [US1] `FPInvertNode` 多层路由 + 降级测试：病态输入（元素归属与谱矛盾/厚度撞 Bounds/不收敛）-> 降级单层 + warning，不崩、出报告在 `tests/test_agent.py`（依赖 T008；守 SC-004，确定性无 LLM）

**Checkpoint**: 双层 MVP 端到端可用（CLI/UI/报告/降级/回归）。

---

## Phase 4: User Story 2 - 三层 stack 分析（Priority: P2）

**Goal**: 三层（如 Ti|TiN|Fe）反演 + 渐进降级 3->2->1。
**Independent Test**: 合成三层样品正演 -> 反演 -> 各层成分 + 上两层厚度在容差。

### Tests for User Story 2

- [ ] T012 [P] [US2] 三层合成回收测试（Ti|TiN|Fe）：各层主量成分 ±0.05、上两层厚度 ±25% 在 `tests/test_fp.py`（依赖 T004/T005）

### Implementation for User Story 2

- [ ] T013 [US2] 三层降级路径：`FPInvertNode` 多层降级扩展至三层（3->2->1 渐进，每步 warning）在 `src/smartrum/agent/flows/nodes.py`（依赖 T008；research.md §4）
- [ ] T014 [P] [US2] UI 支持选 3 层 + 每层元素输入在 `src/smartrum/app/streamlit_app.py`（依赖 T010）

**Checkpoint**: 三层 stack 可分析 + 渐进降级。

---

## Phase 5: User Story 3 - 层数估计（Priority: P3）⬜ v1 defer

**Goal**: 用户未声明层数时系统估计。
**v1 不实现**（plan/research.md 决议）：层数自动估计 defer。若后续做，**用确定性谱形启发式**（表层元素 K 系被基底吸收迹象等），**非 LLM**（守宪法 I LLM 白名单：initial_guess/Interpret/Anomaly/ImageCalib，不含层数判定）；低置信必提示用户确认（FR-008）。列为后续阶段。

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: 回归/集成/文档。

- [x] T015 [P] 单层回归测试：`declared_layers=None` 走原单层路径，`forward_model`/`invert` + 既有 `test_pipeline_sop_order_tabular`/`test_deterministic_run_stable_across_5_runs` 全绿、逐位一致在 `tests/test_fp.py` + `tests/test_agent.py`（守 SC-005/FR-006）
- [ ] T016 多层 e2e：合成多层样品 -> `smartrum analyze <synth> --layers "Au|Cu" --pdf` -> PDF 含层结构节、降级状态在 `tests/test_e2e.py`（依赖 T008/T009；用 `isolated_render_pdf` 子进程隔离）
- [ ] T017 跑 `quickstart.md` 5 场景验证：`uv run pytest` 多层测试全绿 + 手测真实镀层定性（SC-003）+ UI 多层；核对 SC-001..006 在 `specs/001-multi-layer-fp/quickstart.md`
- [ ] T018 [P] 文档更新：README 多层用法 + `演进路线-FP+AI.md` 阶段 10 多层 FP v1 进度在 `README.md` + `演进路线-FP+AI.md`

---

## Dependencies & Execution Order

### Phase Dependencies
- **Setup（Phase 1）**: 无依赖，立即开始
- **Foundational（Phase 2）**: T002/T003 并行 -> T004 -> T005（依赖 T004）-> T006（依赖 T002）；BLOCKS 所有用户故事
- **US1（Phase 3）**: 依赖 Foundational；T007（依赖 T004/T005）-> T008（依赖 T003/T005）-> T009/T010/T011
- **US2（Phase 4）**: 依赖 US1 的 T008；T012（依赖 T004/T005）-> T013（依赖 T008）-> T014（依赖 T010）
- **US3（Phase 5）**: v1 defer
- **Polish（Phase 6）**: T015 并行；T016 依赖 T008/T009；T017 依赖全态；T018 并行

### User Story Dependencies
- **US1（P1）**: Foundational 后开始，无其它故事依赖
- **US2（P2）**: 依赖 US1 的 T008（FPInvertNode 多层基础）；三层降级在双层降级上扩展
- **US3（P3）**: v1 defer

### Parallel Opportunities
- Foundational: T002 ∥ T003（不同文件）
- US1: T009（报告）∥ T010（UI）∥ T007（测试）-- 不同文件，T008 后
- US2: T012（测试）∥ T014（UI）-- 不同文件
- Polish: T015 ∥ T018

---

## Parallel Example: US1

```bash
# Foundational 完成后，US1 并行起：
Task T007: 双层回收测试 in tests/test_fp.py
Task T009: 报告多层字段 in src/smartrum/report/context.py + templates/default.html.j2
Task T010: UI 双层输入 in src/smartrum/app/streamlit_app.py
# T008（FPInvertNode 扩展）是 T010/T011 的依赖，先做
```

---

## Implementation Strategy

### MVP First（仅 US1）
1. Phase 1 Setup + Phase 2 Foundational（T001-T006）-- 多层引擎 + 输入
2. Phase 3 US1（T007-T011）-- 双层端到端 + 降级
3. **STOP 验证**: 双层合成回收 + 降级 + 单层回归全绿（SC-001/002/004/005）
4. T016 e2e + T017 quickstart 验证

### Incremental Delivery
1. Foundational -> 引擎就绪
2. US1 -> 双层 MVP 可用（CLI/UI/报告/降级）
3. US2 -> 三层扩展（渐进降级 + UI 3 层）
4. Polish -> 回归/e2e/文档

### US3 不在 v1
层数自动估计 defer（确定性启发式，非 LLM，后续阶段）。

---

## Notes

- 守宪法 v2.1：准确性优先（多层结论物理反演+用户输入为准）、降级不崩（FR-004）、不 mock LLM（多层测试全确定性）、token 预算（层数决策无 LLM）。
- 加法演进：无新 DAG 节点（`FPInvertNode` 扩展），SOP 不变，eval `_SOP` 不变；单层 `forward_model`/`invert` 保留（FR-006 不回归）。
- 真实样品定性（SC-003）：无 ground truth，仅定性 + 专家目检（Q3）；量化回收靠合成样品。
- 提交粒度：每任务或逻辑组一提交；`outputs/` gitignore。


## Phase 7: Convergence

> /speckit-converge 评估代码 vs spec/plan/tasks 后追加的剩余工作（不改动既有任务）。

- [x] T019 补 FPInvertNode 多层降级判据：invert_multilayer 收敛但残差超阈 / least_squares status≠success / 厚度撞 Bounds 端点时降级单层（现仅异常降级，缺残差/状态/Bounds 判据） per FR-004/SC-004/research.md §4 (partial)
- [x] T020 增 Au|Cu 多层回收测试（Au L 线 La1 + Cu K 线 @50kV）：验证 L 线多层路径 + spec US1/AC1 镀金场景（现仅 Cu|Fe K 线测试） per US1/AC1/FR-005 (partial)
- [x] T021 QuantResult 增 layer_idx 字段、报告 context 按 layer_idx 分层（data-model.md 指定；现用 note 替代） per data-model.md (partial)
- [x] T022 增多层 edge case 降级测试：极薄镀层退化为单层 / 镀层-基底元素重叠 / 单层误声明多层 -> 降级 per spec Edge Cases (partial)
