"""条文工具契约测试（P3.10 `search_regulation` + P3.12 `get_clause`）。

守两条边界：

1. 工具层只做「查」：检索一律走 ``rag`` 接口，返回 ``{items, hint}``；
   空结果是 ``items: []``，**不抛异常、不返回 error**——「库里没有」是一等公民。
2. 条文原文与效力状态只从数据里取，模型与工具都不复述：不存在 ``clause_id``
   返回 ``{error}``，不得拿别的条文凑数。

运行：

    python -m pytest tests/test_tools_regulation.py -q
"""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools import build_default_registry  # noqa: E402

ITEM_FIELDS = ("clause_id", "title", "text", "source", "effective_date", "score")


@pytest.fixture(scope="module")
def registry():
    return build_default_registry()


def _call(registry, name: str, args: dict) -> dict:
    return json.loads(registry.call(name, args))


# ---------------------------------------------------------------------------
# 3.10 注册与 schema：模型看到的参数长什么样
# ---------------------------------------------------------------------------

def test_regulation_tools_registered_with_schema(registry) -> None:
    assert {"search_regulation", "get_clause"} <= set(registry.names())

    search = registry.get("search_regulation").parameters
    assert set(search["properties"]) == {"query", "top_k"}
    assert search["properties"]["query"]["type"] == "string"
    assert search["properties"]["top_k"]["type"] == "integer"
    assert search["required"] == ["query"]  # top_k 有默认值，不是必填

    get = registry.get("get_clause").parameters
    assert set(get["properties"]) == {"clause_id"}
    assert get["properties"]["clause_id"]["type"] == "string"
    assert get["required"] == ["clause_id"]


# ---------------------------------------------------------------------------
# search_regulation：命中、top_k、空结果
# ---------------------------------------------------------------------------

def test_search_returns_items_and_hint(registry) -> None:
    out = _call(registry, "search_regulation", {"query": "试用期最长可以多久", "top_k": 3})
    assert "error" not in out
    assert out["items"], "「试用期最长可以多久」应命中 LCL-19"
    assert out["items"][0]["clause_id"] == "LCL-19"
    assert out["hint"]
    for item in out["items"]:
        for field in ITEM_FIELDS:
            assert field in item, f"items 条目缺字段 {field}"
    assert len(out["items"]) <= 3


def test_search_top_k_is_respected(registry) -> None:
    out = _call(registry, "search_regulation", {"query": "试用期", "top_k": 1})
    assert "error" not in out
    assert len(out["items"]) == 1


def test_search_defaults_to_three_when_top_k_omitted(registry) -> None:
    out = _call(registry, "search_regulation", {"query": "试用期 加班 工资"})
    assert "error" not in out
    assert 1 <= len(out["items"]) <= 3


def test_search_empty_result_returns_items_empty_not_error(registry) -> None:
    """库里没有依据（离婚）→ items: []，不抛错、不返回 error。"""
    out = _call(registry, "search_regulation", {"query": "离婚时财产怎么分割", "top_k": 3})
    assert "error" not in out
    assert out["items"] == []
    assert out["hint"], "空结果也要给提示（上层据此拒答）"


def test_search_fabricated_article_returns_empty(registry) -> None:
    """编造条号（第 999 条）不得拿别条凑数。"""
    out = _call(registry, "search_regulation", {"query": "劳动法第999条规定了什么？", "top_k": 3})
    assert "error" not in out
    assert out["items"] == []


def test_search_invalid_args_return_error(registry) -> None:
    assert "error" in _call(registry, "search_regulation", {"query": "", "top_k": 3})
    assert "error" in _call(registry, "search_regulation", {"query": "   ", "top_k": 3})
    assert "error" in _call(registry, "search_regulation", {"top_k": 3})
    assert "error" in _call(registry, "search_regulation", {"query": "试用期", "top_k": 0})
    assert "error" in _call(registry, "search_regulation", {"query": "试用期", "top_k": -1})
    assert "error" in _call(registry, "search_regulation", {"query": "试用期", "top_k": "abc"})


# ---------------------------------------------------------------------------
# 3.12 get_clause：全文 + 效力状态；不存在给 error
# ---------------------------------------------------------------------------

def test_get_clause_returns_full_text_and_status(registry) -> None:
    out = _call(registry, "get_clause", {"clause_id": "LCL-19"})
    assert "error" not in out
    assert out["clause_id"] == "LCL-19"
    assert out["article"] == "第十九条"
    assert out["title"]
    assert "试用期不得超过六个月" in out["text"]
    assert out["status"] == "现行有效"
    assert out["expired_date"] is None
    assert out["source_url"].startswith("https://flk.npc.gov.cn/")


def test_get_clause_works_across_data_files(registry) -> None:
    """跨法规文件（labor_law_3.json 的 RL-3）同样能取到。"""
    out = _call(registry, "get_clause", {"clause_id": "RL-3"})
    assert "error" not in out
    assert out["clause_id"] == "RL-3"
    assert "年休假" in out["text"] or "年休假" in out["title"]


def test_get_clause_is_case_and_space_tolerant(registry) -> None:
    out = _call(registry, "get_clause", {"clause_id": " lcl-19 "})
    assert "error" not in out
    assert out["clause_id"] == "LCL-19"


def test_get_clause_unknown_id_returns_error(registry) -> None:
    for bad in ("LCL-999", "LCL-19-2", "不存在"):
        out = _call(registry, "get_clause", {"clause_id": bad})
        assert "error" in out, f"{bad} 应返回 error"
        assert "text" not in out, "查不到时不得返回条文正文"


def test_get_clause_invalid_args_return_error(registry) -> None:
    assert "error" in _call(registry, "get_clause", {})
    assert "error" in _call(registry, "get_clause", {"clause_id": ""})
    assert "error" in _call(registry, "get_clause", {"clause_id": "   "})
