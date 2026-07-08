"""节点内小型 ReAct 循环（DeepSeek / OpenAI 兼容协议的 function calling）。

通用 run_react：决策节点内部用 LLM 调工具、观察、再调工具，达 max_turns
时强制 emit_result 收口，Pydantic 校验产出。失败重试上限 2 次；仍失败则节点降级。

工具回 {ok:false} 不抛异常——给 LLM 自我修复机会。
模型走 DeepSeek 官方 API（OpenAI 协议），key/base_url 从 config/env 读。
"""

from __future__ import annotations

import contextvars
import json
from dataclasses import dataclass, field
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


# --------------------------------------------------------------------------- #
# 阶段 5 U#12：会话级 token 预算 + on_event 透传（contextvar）
# run_react 签名不变（mock 测试照过）；ctx 由 run_one 设置，跨 ImageCalib+Assign 累积。
# --------------------------------------------------------------------------- #
@dataclass
class ReactCtx:
    """一次分析内共享的 ReAct 上下文。

    spent 在 run_react 内随每次 LLM 调用累加；budget_tokens 达限则中止 LLM（degraded 返回，
    节点降级为确定性归属——不抛、不致分析空）。on_event 供 UI 流式展示思考轨迹。
    """

    on_event: Optional[Callable[[str, dict], None]] = None
    budget_tokens: Optional[int] = None
    spent: int = 0
    budget_exceeded: bool = False
    warnings: list[str] = field(default_factory=list)


_react_ctx: contextvars.ContextVar[Optional[ReactCtx]] = contextvars.ContextVar(
    "smartrum_react_ctx", default=None
)


def set_react_ctx(ctx: Optional[ReactCtx]) -> contextvars.Token:
    """设置当前 contextvar（返回 token 以便 finally 复位）。"""
    return _react_ctx.set(ctx)


def get_react_ctx() -> Optional[ReactCtx]:
    return _react_ctx.get()


def _budget_outcome(
    ctx: Optional[ReactCtx], tokens_in: int, tokens_out: int, n_turns: int
) -> ReactOutcome:
    """预算超限的降级产物（U#12）：不抛，节点据此走确定性兜底。"""
    warnings: list[str] = []
    if ctx and ctx.budget_tokens:
        warnings.append(f"已达 token 预算上限（{ctx.budget_tokens}），中止 LLM 调用并降级")
    return ReactOutcome(
        result={"_degraded": True, "reason": "budget_exceeded"},
        warnings=warnings, n_turns=n_turns,
        tokens_in=tokens_in, tokens_out=tokens_out, degraded=True,
    )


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
    budget_exempt: bool = False,
) -> ReactOutcome:
    """跑一次 ReAct function-calling 循环。

    Args:
        node_prompt: 该决策节点的指令 prompt。
        tool_map: {tool_name: (schema, handler)}，handler 已绑定 state。
        model: 模型 id，默认取 config.main_model。
        max_turns: 最多多少轮工具调用。
        max_retries: emit 失败/未收口的重试次数。
        on_event: 可选回调，回传每步事件（text/tool_use/tool_result）。
        budget_exempt: 免会话预算约束（InterpretNode 用：轻量综合步骤，不被决策节点
            烧掉的预算挤掉；token 仍计入 ctx.spent 供展示，但不触发降级）。

    Returns:
        ReactOutcome。失败到重试耗尽则 degraded=True。
    """
    settings = get_settings()
    client = _client()
    model = model or settings.main_model
    tools = _to_openai_tools(tool_map)

    # 阶段 5：取 run_one 设置的会话 ctx（on_event 流式 + token 预算）。
    # ctx 为 None（CLI / 测试 / 无 key）时行为与阶段 3 完全一致。
    ctx = get_react_ctx()
    on_event = on_event or (ctx.on_event if ctx else None)
    prior_spent = ctx.spent if ctx else 0

    messages: list[dict] = [{"role": "user", "content": node_prompt}]

    tokens_in = tokens_out = 0
    n_turns = 0
    last_text = ""

    for attempt in range(max_retries + 1):
        degraded = False
        for _ in range(max_turns):
            # 预算预检：前序节点（或本轮已花）超限 → 不再调 LLM，降级收口（U#12）
            if not budget_exempt and ctx and ctx.budget_tokens and (prior_spent + tokens_in + tokens_out) > ctx.budget_tokens:
                out = _budget_outcome(ctx, tokens_in, tokens_out, n_turns)
                ctx.budget_exceeded = True
                ctx.warnings.extend(out.warnings)
                return out
            n_turns += 1
            try:
                resp = client.chat.completions.create(
                    model=model, messages=messages, tools=tools, max_tokens=4096,
                )
            except Exception as e:
                # LLM 调用失败（模型名错/网络/限流/超时）→ 降级收口，不致整个分析崩溃。
                # 与「无 key 降级」一致：决策节点据此走确定性兜底，分析仍可达。
                w = [f"LLM 调用异常: {e}，节点降级"]
                if ctx:
                    ctx.warnings.extend(w)
                return ReactOutcome(
                    result={"_degraded": True, "reason": f"LLM 调用失败: {e}"},
                    warnings=w, n_turns=n_turns,
                    tokens_in=tokens_in, tokens_out=tokens_out, degraded=True,
                )
            usage = resp.usage
            tokens_in += getattr(usage, "prompt_tokens", 0)
            tokens_out += getattr(usage, "completion_tokens", 0)
            if ctx is not None:
                ctx.spent = prior_spent + tokens_in + tokens_out
            # 预算后检：本次调用越线 → 立即收口降级（最多多花一次调用）
            if not budget_exempt and ctx and ctx.budget_tokens and ctx.spent > ctx.budget_tokens:
                out = _budget_outcome(ctx, tokens_in, tokens_out, n_turns)
                ctx.budget_exceeded = True
                ctx.warnings.extend(out.warnings)
                return out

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
                    # 容错：LLM 偶尔把结论字段直接放 args 顶层而非嵌在 result 下
                    if not (isinstance(result, dict) and result):
                        top = {k: v for k, v in args.items() if k != "warnings"}
                        if top:
                            result = top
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


__all__ = ["ReactCtx", "ReactOutcome", "get_react_ctx", "run_react", "set_react_ctx"]
