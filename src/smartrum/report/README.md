# 报告层（`smartrum.report`）

Jinja2 模板 → HTML → WeasyPrint → PDF。内嵌子集化中文字体，PDF 中文不依赖系统装字体。

- `context.py` — `build(AnalysisReport) -> dict`，模型字段拍平 + 中文标签化。
- `render.py` — `render_pdf(ctx, template) -> Path`，Jinja2 + WeasyPrint。
- `templates/` — `default.html.j2`（默认）、`custom.html.j2`（简版示例）。
- `fonts/` — `report-cjk.subset.ttf`（子集字体）+ `build_subset.py`（重跑脚本）。

## 用法

```python
from smartrum.report.context import build
from smartrum.report.render import render_pdf
ctx = build(report)
pdf = render_pdf(ctx, template="default")   # → outputs/<sample_id>_report.pdf
```

CLI：`python -m smartrum.agent.cli data/samples/XRF光谱数据.xlsx --pdf`

## 模板字段白名单（自定义模板可用变量）

模板通过 Jinja2 `{{ }}` 访问以下字段。`context.build()` 是唯一数据入口，新增字段在此加。

### `sample`（封面样品信息）
- `sample_id` `source` `source_label` `detector` `detector_label`
- `quant_form` `quant_form_label` `input_paths`（list）`notes` `created_at`

### `spectrum`
- `sample_id` `source` `source_label` `unit` `n_channels`
- `e_min` `e_max` `energy_uncalibrated`（bool）`intensity_unreliable`（bool）`notes`

### `plot_b64`
光谱图 PNG 的 `data:image/png;base64,...` URI，空串表示无图。

### `assignments`（定性，list，按能量升序，仅已归属）
- `element` `line` `theoretical_kev` `delta_kev`（带 ±）
- `confidence` `confidence_label` `consistency_ok`（bool）`note`

### `quant`（定量，list）
- `element` `concentration`（3 位小数）`form` `form_label`
- `tier` `tier_label` `detected`（bool）`note`

### `qc`（质控，可能为空 `{}`）
- `overall_confidence` `calibration_note` `detector` `detector_label`
- `lod_basis` `lod_basis_label`
- `elements`（list）`element` `lod` `confidence` `detected` `note`

### `artifact_peaks`（未解析/假峰，list）
- `center_kev` `height` `note`

### `summary`
- `n_elements` `n_quant` `n_peaks` `n_artifacts` `quant_sum` `tier` `tier_label`

### `interpretation`（LLM 数据解读，可能为 `None`）
- 由 `InterpretNode` 调 LLM 基于定性/定量/质控结果产出（报告末尾「数据解读与发现」节）。
- `None` 时该节省略（无 API key / token 预算超限 / LLM 解析失败 → 降级省略，并在 `state.meta` 留 warning）。
- 字段：`overview`（str，一段总体解读）`findings`（list[str]，关键发现）
  `anomalies`（list[str]，异常/注意事项）`degraded`（bool）`note`（str）。

### 注入字段（render 自动加，模板直接用）
- `font_b64`：子集字体的 `data:font/truetype;base64,...` URI。

## 自定义模板

1. 复制 `templates/default.html.j2` → `templates/<name>.html.j2`。
2. 编辑区块/样式（字段见上白名单）。
3. `render_pdf(ctx, template="<name>")` 或 CLI `--pdf --template <name>`。

`custom.html.j2` 是简版示例（单页双栏）。autoescape 默认开，note 里 `<` 等自动转义。

## 中文字体（U#11）

`fonts/report-cjk.subset.ttf` 由 `build_subset.py` 生成：扫描 `src/` + `templates/` 的中文，
并上 ASCII + 常用标点 + 常用字安全集，用 `pyftsubset` 子集化，目标几百 KB。

```bash
# 重新子集化（改了模板/代码里的中文后跑）
python src/smartrum/report/fonts/build_subset.py
# 指定源字体（推荐 Noto Sans CJK SC，OFL 可自由分发）
python src/smartrum/report/fonts/build_subset.py --source /path/to/NotoSansSC-Regular.otf
```

> **源字体与许可**：当前提交的子集字体由系统 **Arial Unicode**（macOS 自带）子集化得到，
> 仅限本机/内部使用。**对外分发前请用 Noto Sans CJK SC（OFL）重跑**：
> `build_subset.py --source NotoSansSC-Regular.otf`。
> Noto 取法：`https://github.com/notofonts/noto-cjk` 或 Google Fonts「Noto Sans SC」。
> 新增用字（模板/代码里加了新中文）后重跑脚本即自动捕获。

## 系统依赖（U#10）

WeasyPrint 需系统库 pango / cairo / glib / gdk-pixbuf（cffi dlopen）。

- **macOS**：`brew install pango glib`（本机已装则 `render.py` 自动补
  `DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib`，无需手动设环境变量）。
- **Linux/容器**：Debian `apt install libpango-1.0-0 libpangoft2-1.0-0 libglib2.0-0`
  `libcairo2 libgdk-pixbuf-2.0-0`；Alpine `apk add pango glib cairo gdk-pixbuf`。
- **Dockerfile 示例**：
  ```dockerfile
  FROM python:3.11-slim
  RUN apt-get update && apt-get install -y --no-install-recommends \
      libpango-1.0-0 libpangoft2-1.0-0 libglib2.0-0 libcairo2 libgdk-pixbuf-2.0-0 \
      && rm -rf /var/lib/apt/lists/*
  COPY . /app && pip install -e /app
  ```

PDF 引擎锁死 WeasyPrint（不双轨 reportlab）；若部署环境确装不上系统库，再评估纯 Python 替代，
不在本期处理。
