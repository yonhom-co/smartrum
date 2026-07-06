"""测试工具：在独立子进程中渲染 PDF。

macOS 上 WeasyPrint 的 pango 在主测试进程累积大量 C 扩展调用后偶发 segfault；
子进程为全新解释器，无累积状态，渲染稳定（隔离验证 16/16 通过）。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def isolated_render_pdf(ctx: dict, template: str = "default") -> bytes:
    """在子进程中渲染 PDF，返回 PDF 字节。"""
    script = str(Path(__file__).parent / "_render_pdf_subprocess.py")
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tf:
        out_path = tf.name
    try:
        env = dict(os.environ)
        env["DEEPSEEK_API_KEY"] = ""  # 子进程无需 LLM
        subprocess.run(
            [sys.executable, script, template, out_path],
            input=json.dumps(ctx, ensure_ascii=False).encode("utf-8"),
            check=True,
            cwd=str(Path(__file__).resolve().parents[1]),
            env=env,
            capture_output=True,
        )
        return Path(out_path).read_bytes()
    finally:
        try:
            os.unlink(out_path)
        except OSError:
            pass
