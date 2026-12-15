"""引用校验器测试（P5.1：先写，此时必须失败）。

规则：只允许引用本次召回过的 ``clause_id``；白名单外的一律判为
``unknown_ids``。这是幻觉抑制第三层（生成后校验）的判定函数。
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools.citation import verify_citation  # noqa: E402


def test_unknown_id_is_reported() -> None:
    result = verify_citation("根据 LCL-999 规定，试用期可以随意延长。", ["LCL-19"])

    assert result["valid"] is False
    assert result["unknown_ids"] == ["LCL-999"]


def test_all_cited_ids_allowed_is_valid() -> None:
    result = verify_citation(
        "依据 LCL-19 与 LAL-44。", ["LCL-19", "LAL-44", "LCL-20"]
    )

    assert result["valid"] is True
    assert result["unknown_ids"] == []


def test_no_citation_is_vacuously_valid() -> None:
    result = verify_citation("这个问题需要你补充合同期限。", ["LCL-19"])

    assert result["valid"] is True
    assert result["unknown_ids"] == []


def test_chinese_adjacent_and_lowercase_ids_are_recognized() -> None:
    result = verify_citation("依据lcl-19和LCL-999。", ["LCL-19"])

    assert result["valid"] is False
    assert result["unknown_ids"] == ["LCL-999"]


def test_unknown_ids_are_unique_and_keep_first_seen_order() -> None:
    result = verify_citation(
        "LCL-999 与 LDR-888，再看一次 LCL-999。", ["LCL-19"]
    )

    assert result["valid"] is False
    assert result["unknown_ids"] == ["LCL-999", "LDR-888"]


def test_empty_whitelist_rejects_any_cited_id() -> None:
    result = verify_citation("依据 LCL-19。", [])

    assert result["valid"] is False
    assert result["unknown_ids"] == ["LCL-19"]


def test_none_inputs_are_handled() -> None:
    assert verify_citation(None, None) == {"valid": True, "unknown_ids": []}
    assert verify_citation("依据 LCL-19", None) == {
        "valid": False,
        "unknown_ids": ["LCL-19"],
    }


def test_non_clause_hyphen_tokens_are_ignored() -> None:
    result = verify_citation("工作 3-5 天，COVID-19 不算条文，依据 LCL-19。", ["LCL-19"])

    assert result["valid"] is True
    assert result["unknown_ids"] == []
