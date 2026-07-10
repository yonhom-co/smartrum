# Contracts: 多层 FP 反演（Phase 1）

smartrum 是 library + CLI + UI 项目。接口契约 = core/fp 公开函数（库 API）+ CLI/UI 层输入 + 报告 context 字段。

## 1. core/fp.py 函数契约（库 API，加法扩展）

### forward_model_multilayer（新）

```python
def forward_model_multilayer(
    structure: Structure,            # layers[] 顶->底，多层；基底 thickness_um=0
    instrument: InstrumentParams,
    lines: Iterable[tuple[int, int]], # [(Z, xraylib 线宏)]
) -> dict[tuple[int, int], float]:   # {(Z,line): 相对强度}
```

- 广义 Sherman 多层（仅 primary）：每层发射 × 入射/出射 Beer-Lambert 衰减，层间求和（见 research.md §1）。
- 单层等价：`len(layers)==1` 时退化为既有 `forward_model`（结果一致，保回归）。
- 激发不了（线能≥管压/低于边）返回 0。

### invert_multilayer（新）

```python
def invert_multilayer(
    measured: dict[tuple[int, int], float],   # {(Z,line): 相对强度}
    layer_elements: list[list[str]],           # 顶->底，每层元素符号列表（来自 LayerSpec）
    instrument: InstrumentParams,
    *,
    initial_guess: dict[str, float] | None = None,  # LLM 元素粗浓度（按层映射作初值）
    thickness_bounds: tuple[float, float] = (0.01, 50.0),  # μm
    max_nfev: int | None = None,
    return_nfev: bool = False,
) -> Structure | tuple[Structure, int]:
```

- `least_squares`（TRF 有界）：变量 = 每层 softmax 成分 + 顶层/中间层厚度（基底半无限不拟合）。
- Bounds：厚度 ∈ `thickness_bounds`；成分 softmax 自带 [0,1]。
- 返回 `Structure`（多层，`layers` 顶->底，基底 thickness_um=0）。
- 失败/病态：**调用方**（FPInvertNode）捕获异常或判残差，触发降级（不在此函数内降级，保持纯反演）。

### 既有函数（保留，不改）

- `forward_model`（单层 bulk）、`invert`（单层）-- 单层路径不变（FR-006）。
- `primary_flux`/`production_crosssection`/`mass_attenuation`/`_shell_for_line` -- 复用。

## 2. CLI 契约（cli.py）

```
smartrum analyze <path> --layers "<spec>" [--pdf] [--template default]
```

- `--layers`：层规格，`|` 分层，同层多元素逗号分隔。例：
  - `--layers "Au|Cu"`：顶层 Au，基底 Cu（2 层）。
  - `--layers "Au,Pt|Cu,Fe"`：顶层 Au+Pt，基底 Cu+Fe（2 层）。
  - `--layers "Ti|TiN|Fe"`：3 层。
- 缺省 `--layers`：单层（现状，不变）。
- 解析为 `LayerSpec`，写入 `state.declared_layers`。
- 元素符号大写规范化；未检出元素告警（仍允许，反演时强度为 0）。

## 3. UI 契约（streamlit_app.py）

- 样品表单增「层数」选择（1/2/3）+ 每层元素输入（从检出元素列表多选）。
- 解析为 `LayerSpec` 传 `run_one(declared_layers=...)`。
- 结果区：多层时按层呈现定量表（每层一节，含厚度）；降级时显示降级提示。

## 4. 报告 context 契约（report/context.py + templates）

`context.build()` 增多层字段（`default.html.j2` 条件渲染）：

```python
{
  "structure": {                          # 现有 AnalysisReport.structure
    "n_layers": int,
    "layers": [
      {"idx": 0, "elements": [...], "composition": {el: frac},
       "thickness_um": float | None, "is_substrate": bool},
      ...
    ],
    "multilayer_degraded": bool,          # 是否从多层降级
    "degrade_reason": str | None,
  }
}
```

- 单层（`n_layers==1`）：报告渲染同现状（不显示分层节，保回归）。
- 多层：增「层结构」节（各层成分 + 顶层/中间层厚度 + 层数 + 降级状态）。
- `autoescape=True` 不变（宪法工程约束）。

## 5. FPInvertNode 行为契约（nodes.py 扩展）

```
FPInvertNode.exec(state):
  if quant_tier not in {tier_c, auto}: -> tier_a（现状不变）
  if state.declared_layers and n_layers>1:
      try invert_multilayer(...) -> Structure 多层 + QuantResult[](layer_idx)
      on fail/病态: 降级（减层 -> 单层 invert -> tier_a），warning 留痕
  else:
      invert（单层，现状不变）
  post 返回 action "tier_c"/"tier_a"（不变，SOP 不变）
```

- 多层失败降级不崩（宪法 III）；降级 warning 经 NodeMeta 流转。
- 不引入 LLM 调用（层数/元素归属来自用户 LayerSpec，非 LLM；守宪法 I）。
