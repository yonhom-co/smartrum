"""构建 report/fonts/report-cjk.subset.ttf（U#11 中文字体落地）。

WeasyPrint 出 PDF 若无内嵌中文字体，部署环境（无系统 CJK 字体）会出方块□。
本脚本扫描 src 与模板里实际出现的中文，并上 ASCII + 常用标点 + 常用字安全集，
用 pyftsubset 子集化源字体，输出可 base64 内嵌的小字体（目标几百 KB）。

源字体默认取系统 Arial Unicode（macOS 自带，完整 CJK）。**redistribution 前请
改用 Noto Sans CJK SC（OFL 许可，可自由分发）重跑**——见 report/README.md。
新增用字（如模板/代码里加了新中文）后重跑本脚本即可自动捕获。

用法:
    python src/smartrum/report/fonts/build_subset.py
    python src/smartrum/report/fonts/build_subset.py --source /path/to/NotoSansSC-Regular.otf
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

# 脚本位置：src/smartrum/report/fonts/build_subset.py → 项目根上三级
PROJECT_ROOT = Path(__file__).resolve().parents[4]
PKG_ROOT = PROJECT_ROOT / "src" / "smartrum"
OUT_FONT = Path(__file__).resolve().parent / "report-cjk.subset.ttf"
CHARS_FILE = Path(__file__).resolve().parent / "chars.txt"

# 常用字安全集：覆盖用户可能填的样品名/备注里的常见字（无法穷举，留安全余量）
_CURATED = (
    "样品分析报告光谱图元素浓度含量检出限置信度整体校准说明来源时间"
    "仪器方法定性定量单位表内容封面页眉页脚第页共生成日期检测器类型形态"
    "目标未知半无标强度可靠图像数字化可能未归属峰主系优先于强弱理论实测"
    "偏移伴线自洽比例一致参数默认值阈值范围区间候选权重中位数平滑本底扣除"
    "净计数面积半高宽信噪比局部噪声标准偏差归属结果原子百分重量氧化物毫微"
    "克每升毫摩尔分子离子电子伏特千焦测试数据输入输出报告模板自定义字段"
    "白名单文档说明备注警告错误成功失败跳过降级原因提示信息样品编号来源"
    "通道数能量最小最大计数值单位仪器探测器检出限基础口径窗半峰全宽高斯积分"
    "面积净计数信号噪声比置信确认暂定未解析假峰剔除逃逸和峰靶材散射特征"
    "校准截距斜率增益偏移线性回归标样基本参数法基体吸收修正荧光产额跃迁概率"
    "探测器效率曲线灵敏度归一化总和处理过原始净谱连续谱拟合残差方差均值"
)

# 默认源字体候选（macOS 自带完整 CJK；优先用户 --source）
_DEFAULT_SOURCES = [
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
]

# CJK + 标点 Unicode 范围（用于扫描源码时判定哪些算"中文用字"）
_CJK_RE = re.compile(
    "["  # noqa: E501
    "　-〿"  # CJK 标点 ，。：、（）【】《》
    "一-鿿"  # CJK 统一表意文字
    "＀-￯"  # 全角符号 ％（），
    "]+",
)


def _collect_chars() -> str:
    """扫描 src + 模板的中文，并上 ASCII + 标点 + 常用字安全集。"""
    found: set[str] = set()
    scan_dirs = [PKG_ROOT, PKG_ROOT / "report" / "templates"]
    files: list[Path] = []
    for d in scan_dirs:
        files.extend(d.rglob("*.py"))
        files.extend(d.rglob("*.html.j2"))
    for f in files:
        try:
            text = f.read_text(encoding="utf-8")
        except Exception:
            continue
        for m in _CJK_RE.findall(text):
            found.update(m)
    found.update(_CURATED)
    # ASCII 可打印 + 常见标点
    found.update(chr(c) for c in range(0x20, 0x7F))
    found.update("，。：；、（）【】《》「」『』""''！？·…—－％×÷±≤≥≈→←↑↓°")
    # 排序去重写 chars.txt
    chars = "".join(sorted(found))
    CHARS_FILE.write_text(chars, encoding="utf-8")
    return chars


def _resolve_source(arg: str | None) -> Path:
    if arg:
        p = Path(arg)
        if not p.exists():
            sys.exit(f"指定源字体不存在: {p}")
        return p
    for s in _DEFAULT_SOURCES:
        if Path(s).exists():
            return Path(s)
    sys.exit(
        "找不到默认源字体（macOS Arial Unicode）。请用 --source 指定，"
        "推荐 Noto Sans CJK SC（OFL）：见 report/README.md。"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="子集化 CJK 字体供报告内嵌。")
    ap.add_argument("--source", help="源字体路径（推荐 Noto Sans CJK SC）")
    ap.add_argument("--no-hinting", action="store_true", default=True,
                    help="去 hinting 缩小体积（默认开）")
    args = ap.parse_args()

    source = _resolve_source(args.source)
    chars = _collect_chars()
    print(f"[subset] 源字体: {source}")
    print(f"[subset] 保留字符数: {len(set(chars))}（写 {CHARS_FILE.name}）")

    cmd = [
        sys.executable, "-m", "fontTools.subset",
        str(source),
        f"--text-file={CHARS_FILE}",
        f"--output-file={OUT_FONT}",
        "--no-hinting",
        "--desubroutinize",
        "--drop-tables+=GSUB,GPOS,GDEF,BASE,JSTF",
        "--recalc-bounds",
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"pyftsubset 失败:\n{r.stderr}\n{r.stdout}")
    size_kb = OUT_FONT.stat().st_size / 1024
    print(f"[subset] 输出: {OUT_FONT} ({size_kb:.0f} KB)")
    if size_kb > 2000:
        print(f"[subset] 警告: 子集字体 {size_kb:.0f} KB 偏大，"
              "检查 chars.txt 是否混入大范围用字。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
