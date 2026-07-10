# Data Model: 多层 FP 反演（Phase 1）

扩展现有 `models.py` 实体支持多层。设计原则：加法扩展，单层路径不变（FR-006 不回归）。

## Layer（现有，扩展用法）

```python
class Layer(BaseModel):
    composition: dict[str, float]   # 元素符号 -> 质量分数（层内和≈1）
    thickness_um: float = 0.0       # 0 = 体相/半无限；>0 = 有限厚度层
```

**多层用法**：
- 顶层/中间层：`thickness_um > 0`（参与厚度拟合）。
- 基底（底层）：`thickness_um = 0`（半无限，不拟合厚度）。
- 单层 bulk（现状）：`layers = [Layer(comp, thickness_um=0)]` -- 不变。

## Structure（现有，多层启用）

```python
class Structure(BaseModel):
    layers: list[Layer]   # 顶 -> 底；len==1 单层 bulk，len>1 多层
```

**多层启用**：`forward_model_multilayer` 遍历 `layers`，按层求和 + Beer-Lambert 衰减（见 research.md §1）。单层 `forward_model` 保留（用 `layers[0]`）。

## LayerSpec（新 -- 用户声明的层结构）

```python
class LayerSpec(BaseModel):
    n_layers: int                       # 1/2/3
    layer_elements: list[list[str]]     # 顶 -> 底，每层元素符号列表
    # 校验：n_layers == len(layer_elements)；元素并集 ⊆ 检出元素
```

- 用户输入（CLI `--layers` / UI）解析为 LayerSpec。
- 反演时每层元素集固定（来自 LayerSpec），只拟合质量分数 + 厚度。
- 未显式分配的检出元素默认归基底（底层）。

## QuantResult（现有，扩展 layer_idx）

```python
class QuantResult(BaseModel):
    element: str
    concentration: float
    form: ConcentrationForm = WT_PCT
    tier: QuantTier = TIER_A
    net_counts: float = 0.0
    sensitivity: float = 0.0
    detected: bool = True
    note: str = ""
    layer_idx: Optional[int] = None    # 新：None=单层/bulk；多层时标层索引（0=顶）
```

**多层定量产出**：每层每元素一条 QuantResult，`layer_idx` 标层；`note` 标"层 j"与降级状态。

## QuantTier（现有，不新增枚举）

复用 `TIER_C`（多层也是 FP 物理反演）。单/多层靠 `Structure.layers` 数判断（`len>1` = 多层），不膨胀枚举。报告/QC 据 `len(layers)` 与 `layer_idx` 呈现。

## SharedState（state.py，扩展）

```python
class SharedState(BaseModel):
    # ... 现有字段 ...
    declared_layers: Optional[LayerSpec] = None   # 新：用户声明的层结构
    structure: Optional[Structure] = None         # 现有：反演产出（多层时 len>1）
    initial_guess: Optional[dict[str, float]] = None  # 现有：LLM 初值（按元素，多层时按层映射）
```

- `declared_layers`：UI/CLI 解析后写入；`FPInvertNode` 读取决定单/多层路径。
- `structure`：`invert_multilayer` 产出（多层 Structure）；单层 `invert` 产出单层 Structure（不变）。
- `initial_guess`：LLM 给的元素粗浓度（现有）；多层反演时按元素归属分到对应层作初值。

## 状态流转

```
用户声明层数+元素归属 -> LayerSpec -> state.declared_layers
       |
FPInvertNode: declared_layers.n_layers>1?
   是 -> invert_multilayer(measured, layer_elements, inst, initial_guess) -> Structure(多层) + QuantResult[](layer_idx)
        失败 -> 降级：减层重试 -> 单层 invert -> tier_a
   否 -> invert（单层，现状不变）-> Structure(单层)
       |
报告：context.build() 呈现 layers[]（成分+厚度+层序+降级状态）
```

## 校验规则（对齐 FR）

- LayerSpec：`n_layers ∈ {1,2,3}`；`n_layers == len(layer_elements)`；元素并集 ⊆ 检出元素集。
- 厚度 Bounds：顶层/中间层 ∈ [0.01, 50] μm（可配置）；基底 thickness_um=0。
- 降级留痕：每次降级在 `NodeMeta.warnings` 记原因 + 目标层数（宪法 III）。
