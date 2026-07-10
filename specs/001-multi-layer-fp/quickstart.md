# Quickstart: 多层 FP 反演验证（Phase 1）

 runnable 验证场景，证明多层 FP 端到端可用。不含完整实现/测试代码（见 tasks.md）。

## 前置

```bash
uv sync
cp .env.example .env   # 无 LLM key 也能跑多层（多层是确定性 core，非 LLM）
```

## 场景 1：合成双层回收（守 SC-001/002，确定性）

**目的**：物理正确性 -- 已知层结构正演 -> 反演 -> 回收。

```bash
uv run pytest tests/test_fp.py -k multilayer -v
```

**预期**：
- 2 层无噪：镀层厚度误差 ≤ ±20%，各层主量成分误差 ≤ ±0.05。
- 2 层 +5% 噪声：厚度 ≤ ±30%，成分 ≤ ±0.08。
- 3 层：各层成分 ≤ ±0.05，上两层厚度 ≤ ±25%（SC for US2）。

构造：`forward_model_multilayer(Structure([Au 0.5μm, Cu 半无限]), inst, lines)` -> 加噪 -> `invert_multilayer(measured, [["Au"],["Cu"]], inst)` -> 比对。

## 场景 2：降级不崩（守 SC-004，确定性）

**目的**：多层失败 -> 降级单层 + warning，不崩溃、出报告。

```bash
uv run pytest tests/test_agent.py -k fpinvert_multilayer_degrade -v
```

**预期**：病态输入（元素归属与谱矛盾 / 厚度撞 Bounds / 不收敛）-> `FPInvertNode` 降级单层 tier_c 或 tier_a，`NodeMeta.warnings` 含降级原因，流程不抛、出报告。

## 场景 3：单层回归（守 SC-005，确定性）

**目的**：多层不污染单层路径。

```bash
uv run pytest tests/test_fp.py tests/test_agent.py -q
```

**预期**：现有单层 `forward_model`/`invert` 测试 + `test_pipeline_sop_order_tabular`/`test_deterministic_run_stable_across_5_runs` 全绿，单层结果与现状逐位一致（`declared_layers=None` 走原路径）。

## 场景 4：真实镀层样品定性（守 SC-003）

**目的**：真实样品表层元素正确识别为顶层（非体平均）。

```bash
# 用真实镀层样品（如镀金件）：
uv run smartrum analyze <plated_sample.xlsx> --layers "Au|Cu" --pdf --template default
```

**预期**：报告把 Au 识别为顶层、基底元素归底层，层结构节显示 Au 镀层厚度 + 基底成分；非体平均。无 ground truth，仅定性 + 专家目检（Q3）。

## 场景 5：UI 多层分析

```bash
uv run streamlit run src/smartrum/app/streamlit_app.py
```

**操作**：上传样品 -> 选层数 2 -> 顶层选 Au、基底选 Cu -> 运行分析 -> 结果区按层呈现定量 + 厚度 -> 导出 PDF（含层结构节）。

## 验收对照

| 场景 | 守 | 类型 |
|------|----|------|
| 1 合成回收 | SC-001/002, FR-005 | 确定性（CI） |
| 2 降级 | SC-004, FR-004 | 确定性（CI） |
| 3 单层回归 | SC-005, FR-006 | 确定性（CI） |
| 4 真实定性 | SC-003 | 真实样品（手测） |
| 5 UI 多层 | FR-003 | 手测 |

**CI 门禁**：`uv run pytest` 全绿（含新多层测试）；场景 4/5 手测。真实 LLM（gated `SMARTRUM_RUN_LLM_TESTS=1 SMARTRUM_QUANT_TIER=tier_c`）仅验证 LLM 仍只产 initial_guess、多层反演仍确定性（守宪法 IV）。
