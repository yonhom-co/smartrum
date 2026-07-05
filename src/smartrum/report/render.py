"""报告渲染：Jinja2 → HTML → WeasyPrint → PDF（`report/render.py`）。

- `render_html(ctx, template)`：Jinja2 渲染 HTML，注入子集字体（base64 data URI）。
- `render_pdf(ctx, template, out_path)`：HTML → PDF（WeasyPrint）。
- 模板按名加载（扫 `templates/*.html.j2`），找不到回退 default。
- autoescape=True：note 里可能含 `<`（如「可能<LOD」），必须转义否则破坏 HTML。

U#10 系统依赖：WeasyPrint 需 pango/cairo/glib。macOS 上 cffi dlopen 默认不搜
Homebrew lib 路径，故 import 前补 `DYLD_FALLBACK_LIBRARY_PATH`（/opt/homebrew/lib
或 /usr/local/lib）。Linux/容器见 report/README.md 装系统包。
"""

from __future__ import annotations

import base64
import os
import sys
from pathlib import Path

# macOS Homebrew lib 路径 shim —— 必须在 import weasyprint 之前
if sys.platform == "darwin":
    for _brew in ("/opt/homebrew/lib", "/usr/local/lib"):
        if os.path.isdir(_brew):
            _cur = os.environ.get("DYLD_FALLBACK_LIBRARY_PATH", "")
            os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = _brew + ((":" + _cur) if _cur else "")
            break

from jinja2 import Environment, FileSystemLoader, TemplateNotFound  # noqa: E402
import weasyprint  # noqa: E402

_PKG_DIR = Path(__file__).resolve().parent
_TEMPLATES_DIR = _PKG_DIR / "templates"
_FONTS_DIR = _PKG_DIR / "fonts"
_DEFAULT_FONT = _FONTS_DIR / "report-cjk.subset.ttf"

_env = Environment(
    loader=FileSystemLoader(str(_TEMPLATES_DIR)),
    autoescape=True,
    trim_blocks=True,
    lstrip_blocks=True,
)


def _font_b64() -> str:
    """子集字体 → base64 data URI；字体缺失返回空（WeasyPrint 回退系统字体）。"""
    if not _DEFAULT_FONT.exists():
        return ""
    b64 = base64.b64encode(_DEFAULT_FONT.read_bytes()).decode("ascii")
    return f"data:font/truetype;base64,{b64}"


def available_templates() -> list[str]:
    """列出可用模板名（去 .html.j2 后缀，default 排第一）。"""
    names = [p.stem.rsplit(".html", 1)[0]
             for p in _TEMPLATES_DIR.glob("*.html.j2")]
    names = sorted(set(names), key=lambda n: (n != "default", n))
    return names


def render_html(ctx: dict, template: str = "default") -> str:
    """渲染 HTML。注入 font_b64；模板缺失回退 default。"""
    ctx = {**ctx, "font_b64": _font_b64()}
    try:
        tpl = _env.get_template(f"{template}.html.j2")
    except TemplateNotFound:
        tpl = _env.get_template("default.html.j2")
    return tpl.render(**ctx)


def render_pdf(
    ctx: dict,
    template: str = "default",
    out_path: str | Path | None = None,
) -> Path:
    """渲染 PDF 并落盘，返回路径。

    Args:
        ctx: build() 产出的上下文 dict。
        template: 模板名（不含 .html.j2）。
        out_path: 输出路径；默认 outputs/<sample_id>_report.pdf。
    """
    html_str = render_html(ctx, template)

    if out_path is None:
        from smartrum.config import get_settings
        sid = ctx.get("sample", {}).get("sample_id", "sample")
        out_path = get_settings().output_dir / f"{sid or 'sample'}_report.pdf"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    weasyprint.HTML(string=html_str, base_url=str(_TEMPLATES_DIR)).write_pdf(str(out_path))
    return out_path


__all__ = ["available_templates", "render_html", "render_pdf"]
