"""P4 4.6 双后端对照：app.py 侧边栏切换后端后重建 agent，消息按后端隔离。

用 Streamlit 官方 AppTest 驱动页面（不联网：只构造 agent，不发请求）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = ROOT / "app.py"


def test_app_backend_switch_isolates_messages() -> None:
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception

    # 初始状态：两个后端各自有一条独立的消息列表
    store = at.session_state["messages_by_backend"]
    assert set(store) == {"openai_compat", "ms_agent"}
    assert store["openai_compat"] == [] and store["ms_agent"] == []
    assert at.session_state["agent"].name == "openai_compat"

    # 给 openai_compat 造一段历史，再切到 ms_agent
    store["openai_compat"].append({"role": "user", "content": "旧问题"})
    store["openai_compat"].append({"role": "assistant", "content": "旧回答"})

    at.sidebar.selectbox[0].select("ms_agent").run()
    assert not at.exception
    assert at.session_state["agent"].name == "ms_agent"
    assert at.session_state["messages_by_backend"]["ms_agent"] == []
    assert [m["content"] for m in at.session_state["messages_by_backend"]["openai_compat"]] == [
        "旧问题",
        "旧回答",
    ]

    # 清空当前后端（ms_agent）不影响另一个后端的历史
    at.session_state["messages_by_backend"]["ms_agent"].append(
        {"role": "user", "content": "ms_agent 的问题"}
    )
    at.sidebar.button[0].click().run()
    assert at.session_state["messages_by_backend"]["ms_agent"] == []
    assert len(at.session_state["messages_by_backend"]["openai_compat"]) == 2

    # 切回 openai_compat：历史还在，agent 也换回来了
    at.sidebar.selectbox[0].select("openai_compat").run()
    assert not at.exception
    assert at.session_state["agent"].name == "openai_compat"
    assert [m["content"] for m in at.session_state["messages_by_backend"]["openai_compat"]] == [
        "旧问题",
        "旧回答",
    ]


def test_app_chat_flow_stores_answer_for_current_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """对话框提交后：当前后端追加 user + assistant 两条消息，另一个后端不受影响。"""
    from agents.core import MsAgentAgent, OpenAICompatAgent

    monkeypatch.setattr(
        OpenAICompatAgent, "ask_with_tools",
        lambda self, message: f"fake[{self.name}]:{message}",
    )
    monkeypatch.setattr(
        MsAgentAgent, "ask_with_tools",
        lambda self, message: f"fake[{self.name}]:{message}",
    )

    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception

    at.chat_input[0].set_value("试用期最长可以多久？").run()
    assert not at.exception
    store = at.session_state["messages_by_backend"]
    assert [m["role"] for m in store["openai_compat"]] == ["user", "assistant"]
    assert store["openai_compat"][1]["content"] == "fake[openai_compat]:试用期最长可以多久？"
    assert store["ms_agent"] == []


def test_app_rule_refusal_renders_card_and_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    """真规则门（不联网）：问编造条款 →拒答卡片 + 工具轨迹（命中 0 次），不调模型。"""
    from agents.core import OpenAICompatAgent

    class _NoModel:
        def __getattr__(self, name):
            raise AssertionError("规则拒答不应访问模型客户端")

    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception
    # 把已有 agent 的客户端换成一个「一碰就炸」的哨兵；gate 会先拦住
    at.session_state["agent"]._client = _NoModel()

    at.chat_input[0].set_value("劳动法第999条规定了什么？").run()
    assert not at.exception

    msgs = at.session_state["messages_by_backend"]["openai_compat"]
    assert msgs[-1]["role"] == "assistant"
    assert msgs[-1]["refused"] is True
    assert msgs[-1]["trace"], "拒答前也应有规则门检索轨迹"
    assert msgs[-1]["trace"][0]["summary"] == "未命中"

    values = "\n".join(m.value for m in at.markdown)
    assert "暂不回答" in values
    assert "换个更具体" in values
    labels = [e.label for e in at.expander]
    assert any("工具调用轨迹" in label for label in labels)


def test_app_agent_error_renders_refusal_card(monkeypatch: pytest.MonkeyPatch) -> None:
    from agents.core import AgentError, OpenAICompatAgent

    def boom(self, message):
        raise AgentError("模型接口调用超时（超过 5 秒）。请检查网络后重试。")

    monkeypatch.setattr(OpenAICompatAgent, "ask_with_tools", boom)
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception

    at.chat_input[0].set_value("试用期最长可以多久？").run()
    assert not at.exception
    msgs = at.session_state["messages_by_backend"]["openai_compat"]
    assert msgs[-1]["refused"] is True
    values = "\n".join(m.value for m in at.markdown)
    assert "暂不回答" in values
    assert "超时" in values
