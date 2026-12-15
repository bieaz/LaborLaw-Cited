"""P4 框架后端测试（4.1–4.7）。

守住「基于 ModelScope-Agent」这句话可验证：
- 4.1 `agents/agent.yaml` 能被 `Config.from_task` 加载；
- 4.2/4.7 构造与三种失败路径（缺 Key / 未装 ms_agent / 超时）给人话；
- 4.3 `run()` 返回消息列表，取最后一条 assistant，日志带消息条数；
- 4.4/4.5 `ToolBase` 适配暴露 6 个业务工具、能调起 `search_regulation`。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import agents.core as core_module  # noqa: E402
from agents.core import (  # noqa: E402
    BUSINESS_TOOL_NAMES,
    AgentConfig,
    AgentError,
    MsAgentAgent,
    OpenAICompatAgent,
    _last_assistant_content,
    load_system_prompt,
)
from tools import ToolRegistry, build_default_registry  # noqa: E402

AGENT_YAML = ROOT / "agents" / "agent.yaml"


class _Msg:
    def __init__(self, role: str, content: str):
        self.role = role
        self.content = content


def _registry_with_items() -> ToolRegistry:
    registry = ToolRegistry()

    def stub_search(args):
        return {"items": [{"clause_id": "LCL-19", "title": "试用期", "text": "…",
                           "source": "https://example.test", "effective_date": "2008-01-01",
                           "score": 1.0}], "hint": "ok"}

    registry.register(
        stub_search,
        name="search_regulation",
        description="stub search",
        parameters={"type": "object", "properties": {}, "required": []},
    )
    return registry


# ---------------------------------------------------------------------------
# 4.1 agent.yaml
# ---------------------------------------------------------------------------

def test_agent_yaml_file_exists() -> None:
    assert AGENT_YAML.is_file(), "agents/agent.yaml 不存在"


def test_agent_yaml_loads_with_config_from_task() -> None:
    pytest.importorskip("ms_agent")
    from ms_agent.config import Config

    cfg = Config.from_task(str(AGENT_YAML))

    assert cfg.llm.service == "dashscope"
    assert cfg.generation_config.stream is False
    assert cfg.personalization.enabled is False
    assert cfg.max_chat_round == 5
    plugins = [str(p) for p in cfg.tools.plugins]
    assert any(p.endswith("ms_tools.py") for p in plugins)


# ---------------------------------------------------------------------------
# 4.4 / 4.5 ToolBase 适配
# ---------------------------------------------------------------------------

def test_registry_toolbox_exposes_six_business_tools_only() -> None:
    pytest.importorskip("ms_agent")
    from omegaconf import OmegaConf

    from agents.ms_tools import RegistryToolBox

    box = RegistryToolBox(OmegaConf.create({}))
    assert asyncio.run(box.connect()) is None

    tools = asyncio.run(box._get_tools_inner())
    assert set(tools) == {"labor_law"}

    items = tools["labor_law"]
    names = [item["tool_name"] for item in items]
    assert len(names) == 6, f"应暴露 6 个业务工具，实际：{names}"
    assert set(names) == set(BUSINESS_TOOL_NAMES)
    assert "calculator" not in names and "text_statistics" not in names
    for item in items:
        assert item["server_name"] == "labor_law"
        assert item["description"]
        assert item["parameters"]["type"] == "object"


def test_registry_toolbox_calls_project_registry() -> None:
    pytest.importorskip("ms_agent")
    from omegaconf import OmegaConf

    from agents.ms_tools import RegistryToolBox

    box = RegistryToolBox(OmegaConf.create({}))
    raw = asyncio.run(box.call_tool(
        "labor_law", tool_name="search_regulation",
        tool_args={"query": "试用期最长可以多久", "top_k": 3},
    ))
    data = json.loads(raw)
    assert data["items"][0]["clause_id"] == "LCL-19"


def test_openai_compat_also_exposes_six_business_tools() -> None:
    """两个后端看到同一套工具（6 个业务工具，不含示例 calculator）。"""
    agent = OpenAICompatAgent(config=AgentConfig(), registry=build_default_registry())

    assert agent.available_tools() == list(BUSINESS_TOOL_NAMES)
    schema_names = [schema["function"]["name"] for schema in agent._tool_schemas()]
    assert schema_names == list(BUSINESS_TOOL_NAMES)


# ---------------------------------------------------------------------------
# 4.2 配置注入 + 4.7 错误提示
# ---------------------------------------------------------------------------

def test_ms_agent_builds_ms_config_with_runtime_values() -> None:
    pytest.importorskip("ms_agent")
    agent = MsAgentAgent(
        config=AgentConfig(model="qwen-test", api_key="test-key", temperature=0.1,
                           max_tool_rounds=3, timeout=7),
        registry=_registry_with_items(),
    )

    cfg = agent._build_ms_config()

    assert cfg.llm.service == "dashscope"
    assert cfg.llm.model == "qwen-test"
    assert cfg.llm.dashscope_api_key == "test-key"
    assert cfg.llm.dashscope_base_url
    assert cfg.llm.timeout == 7
    assert cfg.generation_config.temperature == 0.1
    assert cfg.generation_config.stream is False
    assert cfg.prompt.system == load_system_prompt()
    assert cfg.personalization.enabled is False
    assert cfg.max_chat_round == 3
    plugins = [str(p) for p in cfg.tools.plugins]
    assert any(p.endswith("ms_tools.py") for p in plugins)


def test_ms_agent_missing_key_raises_friendly_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """清掉环境 Key 并屏蔽 .env，保证测试不会真的打到模型接口。"""
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.setattr(core_module, "DEFAULT_ENV_FILE", tmp_path / "missing.env")
    agent = MsAgentAgent(config=AgentConfig(api_key=""), registry=_registry_with_items())

    with pytest.raises(AgentError, match="DASHSCOPE_API_KEY"):
        agent.ask_with_tools("试用期最长可以多久？")


def test_ms_agent_not_installed_raises_friendly_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "ms_agent", None)
    monkeypatch.setitem(sys.modules, "ms_agent.config", None)
    agent = MsAgentAgent(config=AgentConfig(api_key="fake-key"), registry=_registry_with_items())

    with pytest.raises(AgentError, match="ms[-_]agent"):
        agent._get_agent()


def test_ms_agent_timeout_raises_friendly_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class APITimeoutError(Exception):
        pass

    class SlowMsAgent:
        async def run(self, message):
            raise APITimeoutError("request timed out")

    agent = MsAgentAgent(config=AgentConfig(api_key="fake-key"), registry=_registry_with_items())
    monkeypatch.setattr(agent, "_get_agent", lambda: SlowMsAgent())

    with pytest.raises(AgentError, match="超时"):
        agent.ask_with_tools("试用期最长可以多久？")


def test_ms_agent_generic_error_message_timed_out_is_friendly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """类名不带 timeout、但消息写明 timed out 的包装异常也要识别为超时。"""

    class LLMError(Exception):
        pass

    class SlowMsAgent:
        async def run(self, message):
            raise LLMError("upstream request timed out")

    agent = MsAgentAgent(config=AgentConfig(api_key="fake-key"), registry=_registry_with_items())
    monkeypatch.setattr(agent, "_get_agent", lambda: SlowMsAgent())

    with pytest.raises(AgentError, match="超时"):
        agent.ask_with_tools("试用期最长可以多久？")


def test_ms_retry_defaults_are_one_and_do_not_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ms-agent 默认重试 5 次会让超时等待成倍变长；默认收成 1 次，但尊重用户配置。"""
    monkeypatch.delenv("LLM_RETRY_COUNT", raising=False)
    monkeypatch.delenv("AGENT_RETRY_COUNT", raising=False)

    core_module._apply_ms_retry_defaults()
    assert os.environ["LLM_RETRY_COUNT"] == "1"
    assert os.environ["AGENT_RETRY_COUNT"] == "1"

    monkeypatch.setenv("LLM_RETRY_COUNT", "3")
    core_module._apply_ms_retry_defaults()
    assert os.environ["LLM_RETRY_COUNT"] == "3"


def test_ms_agent_constructs_real_framework_without_network(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """假 Key 也要能真正构造出 LLMAgent（不调模型、不联网），防止适配层退化。"""
    pytest.importorskip("ms_agent")
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.setattr(core_module, "DEFAULT_ENV_FILE", tmp_path / "missing.env")
    monkeypatch.chdir(tmp_path)  # 不让 ms-agent 在仓库里写运行期目录

    agent = MsAgentAgent(
        config=AgentConfig(api_key="fake-key"), registry=_registry_with_items()
    )

    built = agent._get_agent()

    assert built is not None
    assert built is agent._get_agent(), "同一个 MsAgentAgent 应复用已构造的 LLMAgent"


def test_openai_compat_timeout_raises_friendly_error() -> None:
    class APITimeoutError(Exception):
        pass

    class _Completions:
        def create(self, **kwargs):
            raise APITimeoutError("request timed out")

    class _Client:
        class chat:
            completions = _Completions()

    agent = OpenAICompatAgent(
        config=AgentConfig(api_key="fake-key", timeout=5), registry=_registry_with_items()
    )
    agent._client = _Client()

    with pytest.raises(AgentError, match="超时"):
        agent.ask_with_tools("试用期最长可以多久？")


# ---------------------------------------------------------------------------
# 4.3 返回值解析与日志
# ---------------------------------------------------------------------------

def test_last_assistant_content_picks_last_assistant_message() -> None:
    messages = [
        _Msg("system", "sys"),
        _Msg("user", "q"),
        _Msg("assistant", "first"),
        _Msg("tool", "{}"),
        _Msg("assistant", "final answer"),
    ]
    assert _last_assistant_content(messages) == "final answer"
    assert _last_assistant_content([{"role": "assistant", "content": "dict answer"}]) == "dict answer"
    assert _last_assistant_content([]) == ""


def test_ms_agent_returns_answer_and_logs_message_count(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class FakeMsAgent:
        async def run(self, message):
            return [_Msg("system", "sys"), _Msg("user", message), _Msg("assistant", "回答内容")]

    agent = MsAgentAgent(config=AgentConfig(api_key="fake-key"), registry=_registry_with_items())
    monkeypatch.setattr(agent, "_get_agent", lambda: FakeMsAgent())

    with caplog.at_level(logging.INFO, logger="agents.core"):
        answer = agent.ask_with_tools("试用期最长可以多久？")

    assert answer == "回答内容"
    assert any("3" in record.getMessage() and "消息" in record.getMessage()
               for record in caplog.records)
