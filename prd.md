构建基于LLM Agent的光谱分析系统：
参考NMRAgent、LUMIR等Agent框架,(能否从claude code, codex中找到灵感？)
LLM Agent调用专业光谱分析工具（峰识别、定量计算等）,
Agent自主完成从数据输入到报告输出的全流程.

输入：
支持上传Excel（.xlsx/.xls）/csv格式的光谱数据文件 e.g.: @XRF光谱数据.xlsx
支持上传光谱图像（PNG/JPG格式）进行识别 e.g.:XRF光谱图.png

输出：
自动生成包含样品信息、分析结果、光谱图的PDF报告
支持报告模板自定义
报告包含定性分析结果（元素列表）和定量分析结果（含量表）
报告包含分析过程的质控信息（如检出限、置信度）
支持一键导出报告
