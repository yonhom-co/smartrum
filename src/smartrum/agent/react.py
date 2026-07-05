"""节点内小型 ReAct 循环（DeepSeek / OpenAI 兼容协议的 function calling）。

通用 run_react：决策节点内部用 LLM 调工具、观察、再调工具，达 max_turns
时强制 emit_result 收口，Pydantic 校验产出。失败重试上限 2 次；仍失败则节点降级。

工具回 {ok:false} 不抛异常——给 LLM 自我修复机会。
模型走 DeepSeek 官方 API（OpenAI 协议），key/base_url 从 config/env 读。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable, Optional

from openai import OpenAI

from smartrum.agent.state import get_settings
from smartrum.agent.tools import ToolHandler, execute_tool


@dataclass
class ReactOutcome:
    """ReAct 循环产物。"""

    result: dict[str, Any]
    warnings: list[str]
    n_turns: int
    tokens_in: int
    tokens_out: int
    degraded: bool


def _client() -> OpenAI:
    s = get_settings()
    if not s.llm_api_key:
        raise RuntimeError(
            "未配置 DEEPSEEK_API_KEY（写到 .env 或环境变量）。"
            "无 key 时决策节点会走确定性降级。"
        )
    return OpenAI(api_key=s.llm_api_key, base_url=s.llm_base_url)


def _to_openai_tools(tool_map: dict[str, tuple[dict, ToolHandler]]) -> list[dict]:
    """把 Anthropic 风格 schema 列表转 OpenAI function 格式，并加 emit_result。"""
    funcs = [
        {
            "type": "function",
            "function": {
                "name": "emit_result",
                "description": "提交本节点的最终结构化结论。调用此函数即结束节点 ReAct。"
                               "result 为节点结论对象（结构由节点 prompt 规定）；"
                               "warnings 为可选字符串列表。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "result": {"type": "object", "description": "节点结论对象"},
                        "warnings": {
                            "type": "array", "items": {"type": "string"},
                            "description": "可选警告列表",
                        },
                    },
                    "required": ["result"],
                },
            },
        }
    ]
    for name, (schema, _) in tool_map.items():
        funcs.append({
            "type": "function",
            "function": {
                "name": name,
                "description": schema["description"],
                "parameters": schema["input_schema"],
            },
        })
    return funcs


def run_react(
    node_prompt: str,
    tool_map: dict[str, tuple[dict, ToolHandler]],
    *,
    model: Optional[str] = None,
    max_turns: int = 8,
    max_retries: int = 2,
    on_event: Optional[Callable[[str, dict], None]] = None,
) -> ReactOutcome:
    """跑一次 ReAct function-calling 循环。

    Args:
        node_prompt: 该决策节点的指令 prompt。
        tool_map: {tool_name: (schema, handler)}，handler 已绑定 state。
        model: 模型 id，默认取 config.main_model。
        max_turns: 最多多少轮工具调用。
        max_retries: emit 失败/未收口的重试次数。
        on_event: 可选回调，回传每步事件（text/tool_use/tool_result）。

    Returns:
        ReactOutcome。失败到重试耗尽则 degraded=True。
    """
    settings = get_settings()
    client = _client()
    model = model or settings.main_model
    tools = _to_openai_tools(tool_map)

    messages: list[dict] = [{"role": "user", "content": node_prompt}]

    tokens_in = tokens_out = 0
    n_turns = 0
    last_text = ""

    for attempt in range(max_retries + 1):
        degraded = False
        for _ in range(max_turns):
            n_turns += 1
            resp = client.chat.completions.create(
                model=model, messages=messages, tools=tools, max_tokens=4096,
            )
            usage = resp.usage
            tokens_in += getattr(usage, "prompt_tokens", 0)
            tokens_out += getattr(usage, "completion_tokens", 0)

            msg = resp.choices[0].message
            # 文本（思考/说明）
            if msg.content:
                last_text = msg.content
                on_event and on_event("text", {"text": msg.content})

            tool_calls = msg.tool_calls or []

            # 回灌 assistant 消息（保留 tool_calls 以维持协议）
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in tool_calls
                ] or None,
            })

            if not tool_calls:
                degraded = True
                break

            for tc in tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except Exception:
                    args = {}
                on_event and on_event("tool_use", {"name": name, "input": args})

                if name == "emit_result":
                    result = args.get("result", {})
                    warnings = args.get("warnings", []) or []
                    return ReactOutcome(result, warnings, n_turns, tokens_in, tokens_out, False)

                out = execute_tool(tool_map, name, args)
                on_event and on_event("tool_result", {"name": name, "out": out})
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(out, ensure_ascii=False, default=str),
                })

        if attempt < max_retries:
            messages.append({"role": "user", "content":
                "你已用尽工具调用轮数但未调用 emit_result 收口。请立即调用 emit_result 提交结论。"})
            continue

    return ReactOutcome(
        result={"_degraded": True, "reason": "ReAct 未能收口", "last_text": last_text[:500]},
        warnings=["ReAct 未在 max_turns 内收口，节点降级"],
        n_turns=n_turns, tokens_in=tokens_in, tokens_out=tokens_out, degraded=True,
    )


__all__ = ["ReactOutcome", "run_react"]
