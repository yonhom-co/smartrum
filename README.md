# smartrum

> LLM Agent 驱动的 XRF 光谱分析系统：从数据输入（xlsx/csv/光谱图像）到 PDF 报告全流程自主完成。

## 状态

阶段 6 完成（交付）：测试/评测/打包齐全——`smartrum` CLI（analyze/serve/eval）+ 完整回归集
（io/core/agent/report/app/e2e）。全 6 阶段路线见 [`开发计划.md`](开发计划.md)，需求见 [`prd.md`](prd.md)。

## 技术栈

- **Agent 编排**：PocketFlow（宏观 DAG）+ 节点内类 Claude Code tool-use 循环
- **领域内核**：SNIP 本底、scipy 寻峰、xraylib 元素归属、层级定量、质控（确定性，无 LLM）
- **报告**：Jinja2 模板 + WeasyPrint（HTML→PDF），模板可自定义
- **UI**：Streamlit（上传→分析→一键导出）

## 开发环境

要求：Python ≥ 3.12、[uv](https://docs.astral.sh/uv/)。

```bash
# 1. 创建虚拟环境并安装依赖（uv 自动建 .venv，不污染系统/base）
uv sync

# 2. 配置 API key（Agent 决策节点阶段 3 起需要；无 key 时走确定性降级，M1 仍可达）
cp .env.example .env
# 编辑 .env 填入 DEEPSEEK_API_KEY

# 3. 跑测试
uv run pytest
```

## 运行 UI（阶段 5）

```bash
uv run streamlit run src/smartrum/app/streamlit_app.py
```

浏览器打开后：上传 `data/samples/XRF光谱数据.xlsx`（或光谱图 PNG）→ 填样品信息/定量形态/探测器 →
点「运行分析」（侧栏实时展示 Agent 思考轨迹）→ 查看定性/定量/质控表 → 选模板 → 一键下载 PDF。

- **图像输入**：上传 PNG 后需点 4 个标定点（2 个 X 轴刻度 + 2 个 Y 轴刻度）数字化；Y 轴为对数刻度时勾选（U#5）。
- **鉴权（U#12）**：`export SMARTRUM_UI_PASSWORD=xxx`，或在 `.streamlit/secrets.toml` 的 `[smartrum] password` 配置。未配置=开发开放模式。
- **成本治理（U#12）**：默认 50k tokens/次分析预算，超限中止 LLM 并降级为确定性归属；侧栏显示每次 token 消耗与费用估算。

## CLI（`smartrum`）

```bash
# Agent 端到端跑单个样品（DAG + 节点内 ReAct）→ 终端打印 + PDF
uv run smartrum analyze data/samples/XRF光谱数据.xlsx --print --pdf --template default

# 启动 Streamlit UI（等价于 streamlit run ...）
uv run smartrum serve

# 跑 N 次评测，写 outputs/eval.json（平均轮数/token/成本/SOP 完整性）
uv run smartrum eval --n 5
```

> 也支持 `uv run python -m smartrum.cli ...`。无 `DEEPSEEK_API_KEY` 时决策节点走确定性降级（M1 仍可达）。

## 报告模板自定义

模板为 Jinja2 HTML（`src/smartrum/report/templates/*.html.j2`），`context.build()` 是唯一数据入口。
可用字段白名单（`sample`/`spectrum`/`plot_b64`/`assignments`/`quant`/`qc`/`artifact_peaks`/`summary`）
与自定义步骤见 [`src/smartrum/report/README.md`](src/smartrum/report/README.md)。
内置 `default.html.j2`（全量）与 `custom.html.j2`（简版双栏）两个示例。

## 项目结构

```
smartrum/
├─ src/smartrum/
│  ├─ io/            # 表格解析、图像数字化
│  ├─ core/          # 本底/寻峰/归属/定量/质控/渲染
│  ├─ agent/         # flows/ 节点 + react + state + tools
│  ├─ report/        # 模板 + 渲染（见 report/README.md 字段白名单）
│  ├─ eval.py        # Agent 评测（写 eval.json）
│  ├─ cli.py         # smartrum CLI（analyze/serve/eval）
│  └─ app/           # Streamlit UI
├─ data/
│  ├─ samples/       # 回归样本（XRF光谱数据.xlsx / XRF光谱图.png）
│  └─ reference/     # 元素谱线表等参考
├─ tests/            # io/core/agent/report/app/e2e 回归
└─ outputs/          # 生成的报告/中间产物/eval.json（gitignore）
```

详细阶段计划、风险清单（U#1–U#12）见 [`开发计划.md`](开发计划.md)。
