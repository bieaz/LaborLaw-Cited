"""P5 幻觉抑制链路测试（5.3 规则拒答 / 5.6 异常兜底 / 5.8 工具轨迹）。

用假模型客户端驱动，不联网：
- 检索工具返回空 items → 直接拒答，不进行下一轮模型调用；
- 模型答案引用未召回过的 clause_id → 引用校验降级为拒答；
- 缺 Key / 错 Key / 超时 / 空输入 / 知识库缺失 → 人话错误；
- 工具轨迹记录工具名、入参、结果摘要（供 P5.8 UI 展开）。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import agents.core as core_module  # noqa: E402
from agents.core import (  # noqa: E402
    CITATION_FALLBACK_TEXT,
    REFUSAL_TEXT,
    AgentConfig,
    AgentError,
    MsAgentAgent,
    OpenAICompatAgent,
    search_gate,
)
from tools import ToolRegistry  # noqa: E402


# ---------------------------------------------------------------------------
# 假客户端 / 假响应
# ---------------------------------------------------------------------------

class _Func:
    def __init__(self, name: str, arguments: dict):
        self.name = name
        self.arguments = arguments


class _Call:
    def __init__(self, name: str, arguments: dict, call_id: str = "call_1"):
        self.id = call_id
        self.function = _Func(name, arguments)


class _Message:
    def __init__(self, content: str = "", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []


class _Choice:
    def __init__(self, message: _Message):
        self.message = message


class _Response:
    def __init__(self, message: _Message):
        self.choices = [_Choice(message)]


class _FakeCompletions:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def create(self, **kwargs):
        index = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        item = self._responses[index]
        if isinstance(item, Exception):
            raise item
        if callable(item):
            item = item(kwargs)
        return item


class _FakeClient:
    def __init__(self, responses):
        self.chat = type("_Chat", (), {})()
        self.chat.completions = _FakeCompletions(responses)


def _tool_call_message(name: str, args: dict) -> _Response:
    return _Response(_Message("", [_Call(name, args)]))


def _final_message(content: str) -> _Response:
    return _Response(_Message(content))


class _StubRegistry:
    """带 search_regulation 的最小注册表：每次调用 search 按预设序列返回。"""

    def __init__(self, search_payloads, extra_tools=None):
        self._payloads = list(search_payloads)
        self.calls = []
        self._extra = extra_tools or {}

    def __contains__(self, name):
        return name == "search_regulation" or name in self._extra

    def all(self):
        return []

    def call(self, name, args=None):
        self.calls.append((name, args or {}))
        if name == "search_regulation":
            payload = self._payloads[min(len(self.calls) - 1, len(self._payloads) - 1)]
        elif name in self._extra:
            payload = self._extra[name]
        else:
            payload = {"error": f"未知工具 {name}"}
        if isinstance(payload, Exception):
            raise payload
        if isinstance(payload, str):
            return payload
        return json.dumps(payload, ensure_ascii=False)


def _hit(clause_id: str) -> dict:
    return {
        "items": [{
            "clause_id": clause_id, "title": "标题", "text": "原文",
            "source": "https://example.test", "effective_date": "2008-01-01",
            "score": 1.0,
        }],
        "hint": "ok",
    }


# ---------------------------------------------------------------------------
# 5.3 规则层：检索空 / 工具返回空 → 直接拒答，不调模型
# ---------------------------------------------------------------------------

def test_openai_tool_empty_result_refuses_without_second_model_call() -> None:
    registry = _StubRegistry([_hit("LCL-19"), {"items": [], "hint": "none"}])
    client = _FakeClient([
        _tool_call_message("search_regulation", {"query": "换个词", "top_k": 3}),
        AssertionError("工具返回空后不应再调用模型"),
    ])
    agent = OpenAICompatAgent(config=AgentConfig(api_key="fake"), registry=registry)
    agent._client = client

    answer = agent.ask_with_tools("试用期最长可以多久？")

    assert answer == REFUSAL_TEXT
    assert agent.last_refused is True
    assert client.chat.completions.calls == 1
    assert agent.last_trace[-1]["tool"] == "search_regulation"
    assert agent.last_trace[-1]["summary"] == "未命中"
    assert agent.last_trace[-1]["source"] == "model"
    assert agent.last_trace[0]["source"] == "rule_gate"


def test_openai_tool_search_error_refuses_without_second_model_call() -> None:
    registry = _StubRegistry([_hit("LCL-19"), {"error": "检索失败：data 目录缺失"}])
    client = _FakeClient([
        _tool_call_message("search_regulation", {"query": "换个词", "top_k": 3}),
        AssertionError("知识库报错后不应再调用模型"),
    ])
    agent = OpenAICompatAgent(config=AgentConfig(api_key="fake"), registry=registry)
    agent._client = client

    answer = agent.ask_with_tools("试用期最长可以多久？")

    assert "知识库暂时不可用" in answer
    assert "data/" in answer
    assert agent.last_refused is True
    assert client.chat.completions.calls == 1
    assert agent.last_trace[-1]["summary"].startswith("出错：")


# ---------------------------------------------------------------------------
# 5.2 + 引用白名单：模型编造不在召回结果里的 clause_id → 降级
# ---------------------------------------------------------------------------

def test_openai_unknown_citation_is_downgraded() -> None:
    registry = _StubRegistry([_hit("LCL-19")])
    client = _FakeClient([_final_message("依据 LCL-999，试用期可随意约定。")])
    agent = OpenAICompatAgent(config=AgentConfig(api_key="fake"), registry=registry)
    agent._client = client

    answer = agent.ask_with_tools("试用期最长可以多久？")

    assert answer == CITATION_FALLBACK_TEXT
    assert agent.last_refused is True
    assert "LCL-999" not in answer


def test_openai_allowed_citation_passes() -> None:
    registry = _StubRegistry([_hit("LCL-19")])
    client = _FakeClient([_final_message("依据 LCL-19，试用期最长六个月。")])
    agent = OpenAICompatAgent(config=AgentConfig(api_key="fake"), registry=registry)
    agent._client = client

    answer = agent.ask_with_tools("试用期最长可以多久？")

    assert answer == "依据 LCL-19，试用期最长六个月。"
    assert agent.last_refused is False


def test_openai_tool_retrieval_expands_allowed_ids_and_traces() -> None:
    registry = _StubRegistry(
        [_hit("LCL-19"), _hit("LCL-47")],
        extra_tools={"calc_severance": {"amount": 24000, "basis": "LCL-47"}},
    )
    client = _FakeClient([
        _tool_call_message("search_regulation", {"query": "经济补偿", "top_k": 3}),
        _tool_call_message("calc_severance", {"monthly_wage": 8000, "years": 3}),
        _final_message("依据 LCL-47，经济补偿为 24000 元。"),
    ])
    agent = OpenAICompatAgent(config=AgentConfig(api_key="fake"), registry=registry)
    agent._client = client

    answer = agent.ask_with_tools("我工作三年被裁员，月薪8000元，经济补偿怎么算？")

    assert answer == "依据 LCL-47，经济补偿为 24000 元。"
    assert agent.last_refused is False
    trace = agent.last_trace
    assert [step["tool"] for step in trace] == [
        "search_regulation", "search_regulation", "calc_severance",
    ]
    assert trace[0]["summary"] == "命中 1 条"      # 规则门预检索
    assert trace[0]["source"] == "rule_gate"
    assert trace[1]["summary"] == "命中 1 条"      # 模型检索
    assert trace[1]["source"] == "model"
    assert trace[2]["args"] == {"monthly_wage": 8000, "years": 3}
    assert trace[2]["summary"] == "计算完成"
    assert trace[2]["source"] == "model"


def test_ms_agent_unknown_citation_is_downgraded(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeMsAgent:
        async def run(self, message):
            return [
                {"role": "user", "content": message},
                {"role": "assistant", "content": "依据 LCL-999 的规定。"},
            ]

    agent = MsAgentAgent(
        config=AgentConfig(api_key="fake"), registry=_StubRegistry([_hit("LCL-19")])
    )
    monkeypatch.setattr(agent, "_get_agent", lambda: FakeMsAgent())

    answer = agent.ask_with_tools("试用期最长可以多久？")

    assert answer == CITATION_FALLBACK_TEXT
    assert agent.last_refused is True


def test_ms_agent_tool_messages_add_allowed_ids_and_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeMsAgent:
        async def run(self, message):
            return [
                {"role": "user", "content": message},
                {
                    "role": "assistant", "content": "",
                    "tool_calls": [{
                        "id": "c1", "tool_name": "labor_law---search_regulation",
                        "arguments": '{"query": "经济补偿", "top_k": 3}',
                    }],
                },
                {
                    "role": "tool", "tool_call_id": "c1",
                    "name": "labor_law---search_regulation",
                    "content": json.dumps({"items": [{"clause_id": "LCL-47"}], "hint": "ok"},
                                          ensure_ascii=False),
                },
                {"role": "assistant", "content": "依据 LCL-47，补偿 24000 元。"},
            ]

    agent = MsAgentAgent(
        config=AgentConfig(api_key="fake"), registry=_StubRegistry([_hit("LCL-19")])
    )
    monkeypatch.setattr(agent, "_get_agent", lambda: FakeMsAgent())

    answer = agent.ask_with_tools("我工作三年被裁员，经济补偿怎么算？")

    assert answer == "依据 LCL-47，补偿 24000 元。"
    assert agent.last_refused is False
    assert [step["tool"] for step in agent.last_trace] == [
        "search_regulation", "search_regulation",
    ]
    assert agent.last_trace[1]["args"] == {"query": "经济补偿", "top_k": 3}
    assert agent.last_trace[1]["summary"] == "命中 1 条"
    assert agent.last_trace[0]["source"] == "rule_gate"
    assert agent.last_trace[1]["source"] == "ms_agent"


def test_ms_agent_empty_tool_result_becomes_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    """R2 封口：模型自行检索返回空 items 时，最终答案确定性降为拒答。"""
    class FakeMsAgent:
        async def run(self, message):
            return [
                {"role": "user", "content": message},
                {
                    "role": "assistant", "content": "",
                    "tool_calls": [{
                        "id": "c1", "tool_name": "labor_law---search_regulation",
                        "arguments": '{"query": "不存在", "top_k": 3}',
                    }],
                },
                {
                    "role": "tool", "tool_call_id": "c1",
                    "name": "labor_law---search_regulation",
                    "content": json.dumps({"items": [], "hint": "none"}, ensure_ascii=False),
                },
                {"role": "assistant", "content": "依据 LCL-19，随便编一个答案。"},
            ]

    agent = MsAgentAgent(
        config=AgentConfig(api_key="fake"), registry=_StubRegistry([_hit("LCL-19")])
    )
    monkeypatch.setattr(agent, "_get_agent", lambda: FakeMsAgent())

    answer = agent.ask_with_tools("试用期最长可以多久？")

    assert answer == REFUSAL_TEXT
    assert agent.last_refused is True
    assert agent.last_trace[-1]["summary"] == "未命中"


def test_ms_agent_tool_error_returns_knowledge_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeMsAgent:
        async def run(self, message):
            return [
                {"role": "user", "content": message},
                {
                    "role": "assistant", "content": "",
                    "tool_calls": [{
                        "id": "c1", "tool_name": "labor_law---search_regulation",
                        "arguments": '{"query": "试用期", "top_k": 3}',
                    }],
                },
                {
                    "role": "tool", "tool_call_id": "c1",
                    "name": "labor_law---search_regulation",
                    "content": json.dumps({"error": "检索失败：data 目录缺失"}, ensure_ascii=False),
                },
                {"role": "assistant", "content": "依据 LCL-19，随便编一个答案。"},
            ]

    agent = MsAgentAgent(
        config=AgentConfig(api_key="fake"), registry=_StubRegistry([_hit("LCL-19")])
    )
    monkeypatch.setattr(agent, "_get_agent", lambda: FakeMsAgent())

    answer = agent.ask_with_tools("试用期最长可以多久？")

    assert "知识库暂时不可用" in answer
    assert "data/" in answer
    assert agent.last_refused is True


# ---------------------------------------------------------------------------
# 越界规则边界：过去的修订要放行、只看裁决语境的胜算不误拒
# ---------------------------------------------------------------------------

def test_out_of_scope_allows_past_revision_and_context_less_win_rate() -> None:
    from datetime import date

    assert core_module._out_of_scope_reason("劳动合同法 2012 年修订了什么？") is None
    assert core_module._out_of_scope_reason("开庭前怎么评估胜算？") is None

    future_year = date.today().year + 1
    assert core_module._out_of_scope_reason(
        f"听说劳动合同法 {future_year} 年要修订，赔偿会翻倍吗？"
    ) == core_module.UNENACTED_LAW_TEXT
    assert core_module._out_of_scope_reason("申请劳动仲裁能赢吗？") == (
        core_module.OUTCOME_PREDICTION_TEXT
    )


# ---------------------------------------------------------------------------
# 5.6 异常兜底：错 Key / 空输入 / 知识库缺失
# ---------------------------------------------------------------------------

def test_openai_wrong_key_gives_friendly_error() -> None:
    class AuthenticationError(Exception):
        pass

    client = _FakeClient([AuthenticationError("Error code: 401 - invalid_api_key")])
    agent = OpenAICompatAgent(
        config=AgentConfig(api_key="wrong-key", timeout=5),
        registry=_StubRegistry([_hit("LCL-19")]),
    )
    agent._client = client

    with pytest.raises(AgentError, match="无效|401"):
        agent.ask_with_tools("试用期最长可以多久？")


def test_ms_agent_wrong_key_gives_friendly_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class AuthenticationError(Exception):
        pass

    class FakeMsAgent:
        async def run(self, message):
            raise AuthenticationError("Error code: 401 - invalid_api_key")

    agent = MsAgentAgent(
        config=AgentConfig(api_key="wrong-key"), registry=_StubRegistry([_hit("LCL-19")])
    )
    monkeypatch.setattr(agent, "_get_agent", lambda: FakeMsAgent())

    with pytest.raises(AgentError, match="无效|401"):
        agent.ask_with_tools("试用期最长可以多久？")


def test_empty_input_refuses_without_touching_model() -> None:
    class _NoModel:
        def __getattr__(self, name):
            raise AssertionError("空输入不应访问模型客户端")

    agent = OpenAICompatAgent(
        config=AgentConfig(api_key="fake"), registry=_StubRegistry([_hit("LCL-19")])
    )
    agent._client = _NoModel()

    answer = agent.ask_with_tools("   ")

    assert "请输入" in answer
    assert agent.last_refused is True


def test_empty_input_ms_agent_does_not_build_framework(monkeypatch: pytest.MonkeyPatch) -> None:
    agent = MsAgentAgent(
        config=AgentConfig(api_key="fake"), registry=_StubRegistry([_hit("LCL-19")])
    )
    monkeypatch.setattr(
        agent, "_get_agent", lambda: pytest.fail("空输入不应构造 ms_agent")
    )

    assert "请输入" in agent.ask_with_tools("")


def test_knowledge_base_error_message_mentions_data_dir() -> None:
    blocked = search_gate(
        _StubRegistry([{"error": "检索失败：data 目录缺失"}]), "试用期最长可以多久？"
    )

    assert blocked is not None
    assert "知识库暂时不可用" in blocked
    assert "data/" in blocked
