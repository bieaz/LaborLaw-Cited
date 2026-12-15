"""P5.4 / P5.8 界面组件测试：拒答卡片 + 工具轨迹（Streamlit AppTest，不联网）。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def _run_component_script(body: str):
    script = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from ui.components import render_refusal, render_trace, render_answer\n"
        + body
    )
    return AppTest.from_string(script).run()


def test_render_refusal_is_carded_with_reason_and_suggestion() -> None:
    at = _run_component_script(
        'render_refusal("未找到相关条文：当前知识库中没有可以依据的规定。")\n'
    )

    assert not at.exception
    values = "\n".join(m.value for m in at.markdown)
    assert "暂不回答" in values
    assert "未找到相关条文" in values
    assert "换个更具体" in values


def test_render_refusal_handles_empty_reason() -> None:
    at = _run_component_script("render_refusal('')\n")

    assert not at.exception
    values = "\n".join(m.value for m in at.markdown)
    assert "暂不回答" in values
    assert values.strip()


def test_render_trace_shows_tool_args_and_summary() -> None:
    trace = [
        {"tool": "search_regulation", "args": {"query": "试用期 最长", "top_k": 3},
         "summary": "命中 3 条", "source": "rule_gate"},
        {"tool": "calc_severance", "args": {"monthly_wage": 8000, "years": 3},
         "summary": "计算完成", "source": "model"},
    ]
    at = _run_component_script(f"render_trace({trace!r})\n")

    assert not at.exception
    assert len(at.expander) == 1
    assert "工具调用轨迹（2 次）" in at.expander[0].label
    text = "\n".join(m.value for m in at.markdown) + "\n" + "\n".join(
        c.value for c in at.caption
    )
    assert "search_regulation" in text
    assert "calc_severance" in text
    assert "试用期 最长" in text
    assert "命中 3 条" in text
    assert "计算完成" in text
    assert "规则门预检索" in text
    assert "模型调用" in text


def test_render_trace_empty_renders_nothing() -> None:
    at = _run_component_script("render_trace([])\nrender_trace(None)\n")

    assert not at.exception
    assert len(at.expander) == 0
