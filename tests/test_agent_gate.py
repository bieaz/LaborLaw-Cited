"""规则层检索门测试（P3 出口：拒答类不调用模型）。

三条不可破约束之一：**检索为空直接拒答，不进模型**。这里用 stub 检索工具
钉死 gate 的放行/拦截语义，再用真实知识库验证「劳动法第 999 条」被拦、
「试用期最长可以多久」放行。
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.core import (  # noqa: E402
    REFUSAL_TEXT,
    AgentConfig,
    OpenAICompatAgent,
    search_gate,
)
from tools import ToolRegistry, build_default_registry  # noqa: E402


def _registry_returning(payload: dict) -> ToolRegistry:
    registry = ToolRegistry()

    def stub_search(args):
        return payload

    registry.register(
        stub_search,
        name="search_regulation",
        description="stub search",
        parameters={"type": "object", "properties": {}, "required": []},
    )
    return registry


def test_gate_blocks_empty_items() -> None:
    registry = _registry_returning({"items": [], "hint": "未检索到相关条文"})

    assert search_gate(registry, "劳动法第999条规定了什么？") == REFUSAL_TEXT


def test_gate_allows_non_empty_items() -> None:
    registry = _registry_returning({"items": [{"clause_id": "LCL-19"}]})

    assert search_gate(registry, "试用期最长可以多久？") is None


def test_gate_blocks_when_search_errors() -> None:
    registry = _registry_returning({"error": "加载知识库失败"})

    blocked = search_gate(registry, "试用期最长可以多久？")

    assert blocked is not None
    assert "知识库" in blocked


def test_gate_refuses_blank_message() -> None:
    registry = _registry_returning({"items": [{"clause_id": "LCL-19"}]})

    blocked = search_gate(registry, "   ")

    assert blocked is not None and blocked.strip()


def test_blocked_question_never_touches_model() -> None:
    """命中空结果时客户端都不会被访问——证明不是「调了模型再拒」。"""
    registry = _registry_returning({"items": []})
    agent = OpenAICompatAgent(config=AgentConfig(api_key=""), registry=registry)

    class _NoModelClient:
        def __getattr__(self, name):
            raise AssertionError(f"不应访问模型客户端属性 {name}")

    agent._client = _NoModelClient()

    assert agent.ask_with_tools("劳动法第999条规定了什么？") == REFUSAL_TEXT


def test_ms_agent_blocked_question_never_builds_framework(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agents.core import MsAgentAgent

    registry = _registry_returning({"items": []})
    agent = MsAgentAgent(config=AgentConfig(api_key="fake"), registry=registry)
    monkeypatch.setattr(
        agent, "_get_agent", lambda: pytest.fail("规则拒答不应构造 ms_agent")
    )

    assert agent.ask_with_tools("劳动法第999条规定了什么？") == REFUSAL_TEXT
    assert agent.last_refused is True
    assert agent.last_trace and agent.last_trace[0]["summary"] == "未命中"


def test_gate_with_real_retriever() -> None:
    registry = build_default_registry()

    assert search_gate(registry, "劳动法第999条规定了什么？") == REFUSAL_TEXT
    assert search_gate(registry, "试用期最长可以多久？") is None


def test_gate_skips_when_tool_missing() -> None:
    """自定义 registry 没有检索工具时放行，不把通用 agent 绑死到劳动法工具。"""
    registry = ToolRegistry()
    assert search_gate(registry, "任意问题") is None
