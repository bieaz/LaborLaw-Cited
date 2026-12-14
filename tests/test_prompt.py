"""系统提示词外置测试（P2.11 / 2.12）。

提示词从代码里搬进 markdown 之后，有两个新风险：

1. 文件被改名/删掉 → 程序照跑，但模型行为悄悄变了；
2. 环境变量覆盖失效 → P7 现场想换口吻换不了。

这两条都写成断言，比"我看过了"可靠。
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import agents.core as core  # noqa: E402
from agents.core import AgentConfig, load_system_prompt  # noqa: E402


def test_prompt_file_exists() -> None:
    assert core.DEFAULT_PROMPT_FILE.is_file(), "agents/prompts/system_v1.md 不存在"
    assert core.DEFAULT_PROMPT_FILE.parent.name == "prompts"


def test_prompt_has_four_sections() -> None:
    """四段结构：角色 / 任务 / 硬约束 / 输出格式。"""
    text = core.DEFAULT_PROMPT_FILE.read_text(encoding="utf-8")
    for section in ("角色", "任务", "硬约束", "输出格式"):
        assert section in text, f"提示词缺少「{section}」段"


def test_prompt_keeps_four_hard_constraints() -> None:
    """四条硬约束：只依据检索结果 / 必须带 clause_id / 不参与算术 / 无依据说不知道。"""
    text = core.DEFAULT_PROMPT_FILE.read_text(encoding="utf-8")
    assert "未找到相关条文" in text
    assert "clause_id" in text
    assert "calc_" in text
    assert "不得" in text


def test_config_reads_prompt_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SYSTEM_PROMPT", raising=False)

    prompt = AgentConfig().system_prompt

    assert "劳动法" in prompt
    assert prompt == load_system_prompt()


def test_env_var_overrides_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYSTEM_PROMPT", "临时口吻：只回答是或否。")

    assert AgentConfig().system_prompt == "临时口吻：只回答是或否。"


def test_missing_file_falls_back(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.delenv("SYSTEM_PROMPT", raising=False)
    monkeypatch.setattr(core, "DEFAULT_PROMPT_FILE", tmp_path / "not_exists.md")

    assert load_system_prompt() == core.FALLBACK_SYSTEM_PROMPT
