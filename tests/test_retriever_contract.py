"""检索层契约测试（P2.6：先写，此时必须失败）。

检索是所有条文类问题的**唯一入口**。工具层（``tools/``）只拿到这里返回的
候选条文列表，自己不切词、不打分——这条边界（计划里的 Q2）必须由测试守住。

契约三条：

1. ``Retriever`` 是抽象类，不许直接实例化；
2. ``KeywordRetriever.search(query, top_k)`` 返回 ``list[dict]``，每条至少含
   ``clause_id / title / text / source / effective_date / score``；
3. 没有命中时返回 ``[]``，**不抛异常**——空结果要在上层还能被当成
   「库里没有」来处理（P5.3 的拒答闸门就靠它）。

运行：

    python -m pytest tests/test_retriever_contract.py -q
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.retriever import KeywordRetriever, Retriever  # noqa: E402

CONTRACT_FIELDS = ("clause_id", "title", "text", "source", "effective_date", "score")

# 三条假条文：字段与 data/schema.md 完全一致（source_url 会被映射成 source）
CLAUSES = [
    {
        "clause_id": "LCL-19",
        "law": "中华人民共和国劳动合同法",
        "article": "第十九条",
        "title": "试用期上限",
        "text": "劳动合同期限三个月以上不满一年的，试用期不得超过一个月；"
                "劳动合同期限一年以上不满三年的，试用期不得超过二个月；"
                "三年以上固定期限和无固定期限的劳动合同，试用期不得超过六个月。",
        "effective_date": "2008-01-01",
        "expired_date": None,
        "source_url": "https://flk.npc.gov.cn/demo/LCL-19",
        "tags": ["试用期"],
    },
    {
        "clause_id": "LCL-44",
        "law": "中华人民共和国劳动合同法",
        "article": "第四十四条",
        "title": "加班工资标准",
        "text": "安排劳动者延长工作时间的，支付不低于工资的百分之一百五十的工资报酬；"
                "休息日安排劳动者工作又不能安排补休的，支付不低于工资的百分之二百的工资报酬；"
                "法定休假日安排劳动者工作的，支付不低于工资的百分之三百的工资报酬。",
        "effective_date": "2008-01-01",
        "expired_date": None,
        "source_url": "https://flk.npc.gov.cn/demo/LCL-44",
        "tags": ["加班费"],
    },
    {
        "clause_id": "LCL-10",
        "law": "中华人民共和国劳动合同法",
        "article": "第十条",
        "title": "应当订立书面劳动合同",
        "text": "建立劳动关系，应当订立书面劳动合同。已建立劳动关系，未同时订立书面劳动合同的，"
                "应当自用工之日起一个月内订立书面劳动合同。",
        "effective_date": "2008-01-01",
        "expired_date": None,
        "source_url": "https://flk.npc.gov.cn/demo/LCL-10",
        "tags": ["书面合同"],
    },
]


@pytest.fixture()
def retriever() -> KeywordRetriever:
    return KeywordRetriever(CLAUSES)


def test_retriever_is_abstract() -> None:
    """抽象基类不许直接实例化——保证"换实现"这件事必须落到子类上。"""
    with pytest.raises(TypeError):
        Retriever()  # type: ignore[abstract]


def test_keyword_retriever_implements_interface(retriever: KeywordRetriever) -> None:
    assert isinstance(retriever, Retriever)


def test_returns_contract_fields(retriever: KeywordRetriever) -> None:
    hits = retriever.search("试用期最长可以多久", top_k=2)

    assert hits, "「试用期最长可以多久」应命中第十九条"
    first = hits[0]
    for field in CONTRACT_FIELDS:
        assert field in first, f"返回条目缺少契约字段 {field}"
    assert first["clause_id"] == "LCL-19"
    assert first["title"] == "试用期上限"
    assert isinstance(first["score"], float)


def test_source_field_comes_from_source_url(retriever: KeywordRetriever) -> None:
    """``source_url`` 是数据字段，``source`` 是检索返回值——由 loader/检索层映射。"""
    hit = retriever.search("试用期", top_k=1)[0]
    assert hit["source"] == "https://flk.npc.gov.cn/demo/LCL-19"
    assert "source_url" not in hit


def test_top_k_is_respected(retriever: KeywordRetriever) -> None:
    hits = retriever.search("试用期 加班 工资 书面劳动合同", top_k=1)
    assert len(hits) == 1


def test_results_sorted_by_score_desc(retriever: KeywordRetriever) -> None:
    hits = retriever.search("加班工资怎么算", top_k=3)
    scores = [hit["score"] for hit in hits]
    assert scores == sorted(scores, reverse=True)
    assert hits[0]["clause_id"] == "LCL-44"


def test_no_hit_returns_empty_list_not_error(retriever: KeywordRetriever) -> None:
    assert retriever.search("离婚时财产怎么分割", top_k=3) == []


def test_blank_query_returns_empty_list(retriever: KeywordRetriever) -> None:
    assert retriever.search("   ", top_k=3) == []


def test_empty_knowledge_base_is_not_a_crash() -> None:
    """知识库还没录数据时（P3 之前），检索应返回空列表而不是报错。"""
    assert KeywordRetriever([]).search("试用期", top_k=3) == []
