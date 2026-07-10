# Research: 多层 FP 反演设计决策（Phase 0）

解决 plan.md Technical Context 中 4 个 NEEDS CLARIFICATION。每项：Decision / Rationale / Alternatives。

## 1. 多层正向模型（Beer-Lambert 层间吸收）

**Decision**: 广义 Sherman 多层（仅 primary，Q1）。对每层 j（顶 -> 底，j=0..L-1），谱线 i 的强度贡献：

```
Iᵢⱼ = Cᵢⱼ · ∫_{E_edge}^{E_tube} Φ(E)·τᵢ(E) / (μⱼ(E)/sinα + μⱼ(E_line)/sinβ) dE
        · exp(-Σ_{k<j} μₖ(E)·tₖ/sinα)        # 入射束穿过 0..j-1 层的衰减
        · exp(-Σ_{k<j} μₖ(E_line)·tₖ/sinβ)    # 出射荧光穿过 0..j-1 层的衰减
Iᵢ = Σⱼ Iᵢⱼ
```

- `μⱼ(E)` = 层 j 混合物质量衰减（既有 `mass_attenuation`，按层 composition）。
- `tₖ` = 层 k 厚度（μm，转 cm：×1e-4）；基底（底层）半无限，不出现在出射衰减的有限厚度项（其自身发射按半无限积分，与单层 bulk 一致）。
- 层内积分项与既有单层 `forward_model` 的 Sherman 积分一致，仅 comp 换成层 j 的；新增层间衰减两个 exp 因子。

**Rationale**: 标准 XRF 多层 FP（Sherman 多层扩展）；v1 仅 primary 与单层 v1 一致（Q1）；复用既有 `primary_flux`/`production_crosssection`/`mass_attenuation`/quad 积分框架。

**Alternatives**:
- 蒙特卡洛光子追踪：更准（含散射/二次激发），但实现重、慢，v1 不需要。
- 二次激发项：Q1 已 defer 到后续；v1 仅 primary。

## 2. 多层反演病态处理

**Decision**: `least_squares`（TRF 有界，与单层 `invert` 一致框架），变量与约束：
- 变量 = 每层 softmax 成分（每层独立 softmax，自动非负、层内和=1）+ 顶层/中间层厚度（基底半无限不拟合）。
- **Bounds**：厚度 ∈ [t_min, t_max]（v1 取 0.01–50 μm，可配置）；成分 softmax 自带 [0,1]。
- **先验（关键良态化）**：用户声明的每层元素归属（见 §3）固定每层元素集 -- 把"哪些元素在哪层"从反演变量中移除，大幅降未知数。
- **初值**：LLM `initial_guess`（若有，按层映射）+ 等量；缺省等量起点。
- **正则化**：v1 暂不加 Tikhonov -- 靠 Bounds + 元素归属先验良态化；若实测病态严重（多层/弱信号），再加 Tikhonov 厚度平滑或 L-curve 选参。
- 残差：相对残差（与单层一致），各线等权。

**Rationale**: 与单层 `invert` 同框架（least_squares + softmax + 相对残差），扩展到多层 + 厚度；元素归属先验是多层 FP 良态化的标准做法；Bounds 防厚度发散。

**Alternatives**:
- Tikhonov 正则化：v1 先靠 Bounds + 先验；若病态严重再加（避免过早引入调参复杂度）。
- 贝叶斯先验/MCMC：过重，离线 v1 不需要。
- 全局优化（差分进化）：慢，v1 用局部最小二乘 + 好初值（LLM initial_guess）。

## 3. 每层元素归属的输入契约

**Decision**: 用户声明 **层数 + 每层元素归属**（哪些检出元素属哪层）。
- **CLI**: `--layers "Au|Cu"`（顶层 Au、基底 Cu，`|` 分层，元素符号逗号分隔同层多元素如 `"Au,Pt|Cu"`）。
- **UI**: 每层一个元素多选/输入框（从检出元素列表选）。
- **LayerSpec**（新模型）：`n_layers` + `layer_elements: list[list[str]]`（顶 -> 底）。
- 未显式分配的检出元素默认归基底（底层）。
- 反演时每层元素集固定（来自 LayerSpec），只拟合各层质量分数 + 厚度。

**Rationale**: 固定每层元素集使反演良态（避免 k^n 元素-层组合爆炸）；用户对层结构有先验（知镀层是什么金属）；是多层 FP 标准输入。

**Alternatives**:
- count-only + 自动元素-层分配：组合爆炸（n 元素 k 层 -> k^n），v1 不做；列为 P3 增强方向（确定性谱形启发式，非 LLM -- 守宪法 I 的 LLM 白名单）。
- 自动谱形启发式分元素-层：P3 方向，v1 用用户声明。

## 4. 多层失败降级策略

**Decision**: **渐进降级**（尽量保留层信息，对齐准确性优先）：
- 3 层失败 -> 试 2 层（去掉中间层，元素并入邻层）-> 失败 -> 单层 tier_c（bulk）-> 失败 -> tier_a（经验）。
- 每步降级留 warning 说明降级原因与目标层数。
- **v1 MVP 聚焦双层**：双层失败 -> 单层 tier_c -> tier_a。三层渐进降级作为 P2 扩展实现（spec US2）。
- 降级判定：反演不收敛（least_squares status!=success）/ 残差超阈 / 厚度撞 Bounds 端点 / 元素归属与谱矛盾。

**Rationale**: 渐进降级尽量保留信息（3->2->1），对齐准确性优先；v1 先做双层直降单层（MVP），三层渐进后续；降级不崩（宪法 III）。

**Alternatives**:
- 直降单层（跳过中间层数）：更简，但丢层信息；渐进更符准确性优先。
- 不降级直接报失败：违宪法 III（降级不崩），不可。

## 附：层数自动估计（P3，v1 不做）

spec US3 的层数自动估计：v1 defer。若后续实现，**用确定性谱形启发式**（如表层元素 K 系被基底吸收的迹象、镀层厚度吸收比），**非 LLM** -- 守宪法 I 的 LLM 角色白名单（initial_guess/Interpret/Anomaly/ImageCalib，不含层数判定）。低置信必提示用户确认（FR-008）。
