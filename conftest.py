"""pytest 配置（项目根）。

启用 faulthandler —— segfault 时打印 Python 栈便于定位。

注：macOS 上 WeasyPrint 的 pango 在主测试进程累积大量 C 扩展调用后偶发 segfault
（get_first_line，exit 139）。PDF 渲染测试已改用子进程隔离（tests/_pdf.py
isolated_render_pdf），主进程不调 pango，规避该问题。非 macOS 环境无此问题。
"""

from __future__ import annotations

import faulthandler

faulthandler.enable()
