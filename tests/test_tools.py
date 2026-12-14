"""项目骨架 · 测试

运行：

    pytest -v

不需要 API Key —— 这里只测工具层和配置层。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools import ToolRegistry, build_default_registry  # noqa: E402


def test_registry_contains_default_tools():
    registry = build_default_registry()
    assert "calculator" in registry.names()
    assert "text_statistics" in registry.names()


def test_calculator_basic():
    registry = build_default_registry()
    out = registry.call("calculator", {"expression": "2*3+1"})
    assert "7" in out


def test_calculator_rejects_unsafe_expression():
    """安全：不允许执行任意代码。"""
    registry = build_default_registry()
    out = registry.call("calculator", {"expression": "__import__('os').system('ls')"})
    assert "error" in out


def test_calculator_rejects_division_by_zero():
    registry = build_default_registry()
    out = registry.call("calculator", {"expression": "1/0"})
    assert "error" in out


def test_text_statistics():
    registry = build_default_registry()
    out = registry.call("text_statistics", {"text": "你好世界\nhello"})
    assert "字符数" in out


def test_unknown_tool_returns_error_not_crash():
    registry = build_default_registry()
    out = registry.call("no_such_tool", {})
    assert "error" in out


def test_agent_can_be_created_without_api_key():
    """没有 Key 时构造智能体不应崩溃，只应在真正调用时报错。"""
    from agents.core import AgentError, build_agent

    agent = build_agent(backend="openai_compat")
    assert agent.available_tools()
    if not os.getenv("DASHSCOPE_API_KEY"):
        try:
            agent.chat("hi")
        except AgentError:
            pass
        else:
            raise AssertionError("缺 Key 时应当抛 AgentError")
