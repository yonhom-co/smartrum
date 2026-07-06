"""子进程 PDF 渲染器（从 stdin 读 ctx JSON，渲染到 out_path）。

规避 macOS 上主测试进程累积大量 matplotlib/xraylib/cv2 调用后，WeasyPrint 的 pango
文本排版偶发 segfault（get_first_line，exit 139）。子进程是全新解释器，无累积状态，
渲染稳定。由 tests/_pdf.py:isolated_render_pdf 调用。
"""

from __future__ import annotations

import json
import sys

from smartrum.report.render import render_pdf


def main() -> int:
    ctx = json.load(sys.stdin)
    template = sys.argv[1] if len(sys.argv) > 1 else "default"
    out_path = sys.argv[2]
    render_pdf(ctx, template=template, out_path=out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
