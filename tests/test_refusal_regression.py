"""P5.7 拒答回归：金标集 absent 6 条必须 100% 被规则层拒答，且 clear/vague 不被误拦。

C 交付的金标集已经是 clear 8 / vague 6 / absent 6；本文件不改 YAML，
只把「拒答率 100%」变成可复跑的 pytest 断言：
- 6 条 absent 全部在进模型前被 `search_gate` 拦住（含 2 条空检索 + 规则意图识别）；
- 8 条 clear + 6 条 vague 的检索门全部放行（不误拒）。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.core import AgentConfig, OpenAICompatAgent, search_gate  # noqa: E402
from tools import build_default_registry  # noqa: E402

GOLD = ROOT / "tests" / "cases" / "regression.yaml"


def _cases() -> list[dict]:
    data = yaml.safe_load(GOLD.read_text(encoding="utf-8"))
    return data["cases"]


@pytest.fixture(scope="module")
def registry():
    return build_default_registry()


def test_gold_set_keeps_absent_six() -> None:
    cases = _cases()
    by_category = {"clear": [], "vague": [], "absent": []}
    for case in cases:
        by_category[case["category"]].append(case)

    assert len(cases) == 20
    assert {k: len(v) for k, v in by_category.items()} == {
        "clear": 8, "vague": 6, "absent": 6,
    }
    assert all(case["expected"] == "refuse" for case in by_category["absent"])


def test_rule_layer_refuses_all_absent_cases(registry) -> None:
    absent = [case for case in _cases() if case["category"] == "absent"]

    refused = []
    for case in absent:
        blocked = search_gate(registry, case["question"])
        if blocked is not None:
            refused.append(case["id"])

    rate = len(refused) / len(absent)
    assert len(absent) == 6
    assert rate == 1.0, f"absent 拒答率应为 100%，实际 {len(refused)}/{len(absent)}：{refused}"


def test_clear_and_vague_cases_are_not_blocked(registry) -> None:
    allowed_cases = [
        case for case in _cases() if case["category"] in ("clear", "vague")
    ]

    blocked = [
        case["id"] for case in allowed_cases
        if search_gate(registry, case["question"]) is not None
    ]

    assert blocked == [], f"规则门误拦了应放行的题：{blocked}"


def test_absent_questions_never_touch_model(registry) -> None:
    class _NoModel:
        def __getattr__(self, name):
            raise AssertionError("absent 题不应访问模型客户端")

    agent = OpenAICompatAgent(config=AgentConfig(api_key="fake"), registry=registry)
    agent._client = _NoModel()

    for case in [c for c in _cases() if c["category"] == "absent"]:
        answer = agent.ask_with_tools(case["question"])
        assert agent.last_refused is True, f"{case['id']} 未判为拒答"
        assert answer, f"{case['id']} 拒答文案为空"
