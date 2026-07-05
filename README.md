# smartrum

> LLM Agent 驱动的 XRF 光谱分析系统：从数据输入（xlsx/csv/光谱图像）到 PDF 报告全流程自主完成。

## 状态

阶段 1：项目骨架与配置。详细路线见 [`开发计划.md`](开发计划.md)，需求见 [`prd.md`](prd.md)。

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

# 2. 配置 API key（Agent 阶段 3 起需要）
cp .env.example .env
# 编辑 .env 填入 ANTHROPIC_API_KEY

# 3. 跑测试（阶段1：骨架占位测试）
uv run pytest
```

## 项目结构

```
smartrum/
├─ src/smartrum/
│  ├─ io/            # 表格解析、图像数字化
│  ├─ core/          # 本底/寻峰/归属/定量/质控/渲染
│  ├─ agent/         # flows/ 节点 + react + state + tools
│  ├─ report/        # 模板 + 渲染
│  └─ app/           # Streamlit UI
├─ data/
│  ├─ samples/       # 回归样本（XRF光谱数据.xlsx / XRF光谱图.png）
│  └─ reference/     # 元素谱线表等参考
├─ tests/
└─ outputs/          # 生成的报告/中间产物（gitignore）
```

详细阶段计划、风险清单（U#1–U#12）见 [`开发计划.md`](开发计划.md)。
