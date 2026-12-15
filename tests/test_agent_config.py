"""配置加载回归测试（P3 端到端联调暴露的缺 Key 问题）。

bug：``app.py`` 先 ``AgentConfig(model=model)`` 再传进 ``build_agent``，而
``load_dotenv()`` 原来只在 ``OpenAICompatAgent.__init__`` 里调用——.env 还没加载，
``api_key`` 就取成了空串，首次调用永远报「缺少 DASHSCOPE_API_KEY」，第二次 rerun
因为进程环境已被填上才「突然正常」。

所以这里钉死两点：
1. 不依赖调用顺序：构造 ``AgentConfig()`` 时就必须能读到 .env；
2. 传进来的外部 config 缺 key 时，agent 构造会从环境补全（不覆盖已有非空值）。
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agents.core as core  # noqa: E402
from agents.core import AgentConfig, OpenAICompatAgent  # noqa: E402


def _write_env(tmp_path) -> "os.PathLike[str]":
    env_file = tmp_path / ".env"
    env_file.write_text(
        "DASHSCOPE_API_KEY=test-key-from-dotenv\n"
        "MODEL_NAME=test-model-from-dotenv\n"
        "TEMPERATURE=0.2\n",
        encoding="utf-8",
    )
    return env_file


def test_agent_config_reads_dotenv_without_prior_init(monkeypatch, tmp_path) -> None:
    """新进程里直接构造 AgentConfig()，也要能从 .env 拿到 Key / 模型名。"""
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.delenv("MODEL_NAME", raising=False)
    monkeypatch.delenv("TEMPERATURE", raising=False)
    monkeypatch.setattr(core, "DEFAULT_ENV_FILE", _write_env(tmp_path))

    cfg = AgentConfig()

    assert cfg.api_key == "test-key-from-dotenv"
    assert cfg.model == "test-model-from-dotenv"
    assert cfg.temperature == 0.2


def test_load_dotenv_keeps_non_empty_existing_env(monkeypatch, tmp_path) -> None:
    """已在环境里的非空变量优先于 .env（P7 现场覆盖用）。"""
    monkeypatch.setenv("DASHSCOPE_API_KEY", "from-shell")
    monkeypatch.setattr(core, "DEFAULT_ENV_FILE", _write_env(tmp_path))

    core.load_dotenv()

    assert os.environ["DASHSCOPE_API_KEY"] == "from-shell"


def test_agent_hydrates_prebuilt_config(monkeypatch, tmp_path) -> None:
    """外部先构造好一个 api_key 为空的 config，交给 agent 时也要补上 Key。"""
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.setattr(core, "DEFAULT_ENV_FILE", _write_env(tmp_path))

    cfg = AgentConfig(api_key="")
    agent = OpenAICompatAgent(config=cfg)

    assert agent.config.api_key == "test-key-from-dotenv"
