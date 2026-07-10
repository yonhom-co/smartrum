"""smartrum CLI 入口（阶段 6.4）：analyze / serve / eval。

- analyze <path> [--print] [--state] [--pdf [--template NAME]]：跑 Agent DAG 分析。
- serve：启动 Streamlit UI（上传→分析→一键导出）。
- eval [--n N] [--input PATH]：跑 N 次评测，写 outputs/eval.json（平均轮数/token/成本）。

安装后（uv sync）：`smartrum analyze data/samples/XRF光谱数据.xlsx --pdf`。
未安装时：`uv run python -m smartrum.cli ...` 或 `uv run smartrum ...`。
"""

from __future__ import annotations

import sys
from pathlib import Path


def _serve(extra: list[str]) -> int:
    """启动 Streamlit UI。"""
    import subprocess

    app = str(Path(__file__).resolve().parent / "app" / "streamlit_app.py")
    cmd = [sys.executable, "-m", "streamlit", "run", app, *extra]
    return subprocess.call(cmd)


def _eval(args: list[str]) -> int:
    """跑 N 次评测，写 outputs/eval.json。"""
    from smartrum.eval import run_eval

    n = 5
    input_path = None
    out = None
    it = iter(args)
    for a in it:
        if a == "--n" or a.startswith("--n="):
            n = int(a.split("=", 1)[1] if "=" in a else next(it))
        elif a == "--input" or a.startswith("--input="):
            input_path = a.split("=", 1)[1] if "=" in a else next(it)
        elif a == "--out" or a.startswith("--out="):
            out = a.split("=", 1)[1] if "=" in a else next(it)
        else:
            print(f"eval: 未知参数 {a}")
            return 2
    summary = run_eval(n=n, input_path=input_path, out_path=out)
    print(f"\n[eval] n={summary['n']} llm_mode={summary['llm_mode']} "
          f"avg_n_turns={summary['avg_n_turns']} total_tokens={summary['total_tokens']} "
          f"≈¥{summary['estimated_cost_yuan']}")
    print(f"[eval] SOP 全完成={summary['all_sop_complete']} "
          f"report 齐全={summary['all_report_complete']} 不跳QC={summary['no_qc_skipped']}")
    print(f"[eval] → {summary['eval_path']}")
    return 0


_USAGE = """smartrum — XRF 光谱分析 Agent

用法:
  smartrum analyze <光谱数据.xlsx|csv|png> [--print] [--state] [--pdf [--template default|custom]] [--layers "Au|Cu"]
  smartrum serve [-- <streamlit 参数>]
  smartrum eval [--n 5] [--input PATH] [--out OUT.json]
"""


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(_USAGE)
        return 0 if not argv else 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "analyze":
        from smartrum.agent.cli import main as _analyze
        return _analyze(rest)
    if cmd == "serve":
        return _serve(rest)
    if cmd == "eval":
        return _eval(rest)
    print(f"未知子命令: {cmd}\n")
    print(_USAGE)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
