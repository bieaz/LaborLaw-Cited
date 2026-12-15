"""检索层行为测试（P3.5 索引性能 + P3.6 打分改进）。

覆盖三件事：

1. 3.5：预热 jieba 后，34 条数据「加载 + 建索引」< 200ms；
2. 3.6：查询里带条款号（``第三十九条`` / ``第47条`` / ``LCL-14``）时，精确条文排第一；
3. 3.6：口语同义表达（拖欠工资 / 开除 / 社保 / 年假 / 不签劳动合同）能召回对应条文。

P3.8 的金标集召回率测试等 C 交付 ``tests/cases/regression.yaml`` 后再追加到本文件。
"""

from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.index import tokenize  # noqa: E402
from rag.loader import load_clauses  # noqa: E402
from rag.retriever import KeywordRetriever  # noqa: E402


def _retriever() -> KeywordRetriever:
    return KeywordRetriever(load_clauses())


# ---------------------------------------------------------------------------
# 3.5 索引：预热后加载 + 建索引 < 200ms
# ---------------------------------------------------------------------------

def test_load_and_build_index_fast() -> None:
    """34 条数据加载并建倒排索引，预热后应在 200ms 内完成。"""
    tokenize("预热")  # jieba 首次加载约 0.6s，不计入检索耗时
    start = time.perf_counter()
    clauses = load_clauses()
    retriever = KeywordRetriever(clauses)
    elapsed = time.perf_counter() - start
    assert len(clauses) == 34
    assert len(retriever) == 34
    assert elapsed < 0.2, f"加载+建索引 {elapsed:.3f}s，超过 200ms"


# ---------------------------------------------------------------------------
# 3.6 条款号精确匹配加分
# ---------------------------------------------------------------------------

def test_article_number_query_top1() -> None:
    r = _retriever()
    cases = [
        ("劳动合同法第三十九条", "LCL-39"),
        ("劳动合同法第47条 经济补偿怎么算", "LCL-47"),
        ("劳动法第44条", "LAL-44"),
        ("劳动合同法第十四条", "LCL-14"),
    ]
    for query, expected in cases:
        hits = r.search(query, top_k=3)
        assert hits, f"{query!r} 应有命中"
        assert hits[0]["clause_id"] == expected, (query, [h["clause_id"] for h in hits])


def test_clause_id_query_top1() -> None:
    hits = _retriever().search("LCL-14 无固定期限", top_k=3)
    assert hits and hits[0]["clause_id"] == "LCL-14"


def test_unknown_article_number_returns_empty() -> None:
    """库里没有的条号（编造条款）不得硬凑结果，返回 []。"""
    assert _retriever().search("劳动合同法第999条", top_k=3) == []


# ---------------------------------------------------------------------------
# 3.6 口语同义词扩展
# ---------------------------------------------------------------------------

def test_synonym_arrears_wages() -> None:
    hits = _retriever().search("拖欠工资怎么办", top_k=3)
    ids = [h["clause_id"] for h in hits]
    assert ids, "「拖欠工资」应能召回条文"
    assert ids[0] in {"LAL-50", "LCL-30", "LCL-85"}, ids


def test_synonym_dismissal() -> None:
    ids = [h["clause_id"] for h in _retriever().search("公司开除我怎么办", top_k=3)]
    assert "LCL-39" in ids or "LCL-40" in ids, ids


def test_synonym_social_insurance_resign() -> None:
    ids = [h["clause_id"] for h in _retriever().search("社保没交可以辞职吗", top_k=3)]
    assert "LCL-38" in ids, ids


def test_synonym_annual_leave() -> None:
    ids = [h["clause_id"] for h in _retriever().search("年假有几天", top_k=3)]
    assert ids and ids[0] in {"RL-3", "RL-5"}, ids


def test_synonym_no_written_contract() -> None:
    ids = [h["clause_id"] for h in _retriever().search("不签劳动合同怎么办", top_k=3)]
    assert "LCL-82" in ids or "LCL-10" in ids, ids


# ---------------------------------------------------------------------------
# 基本性质：分数在 [0,1]、降序、无关问题仍为空
# ---------------------------------------------------------------------------

def test_scores_bounded_and_sorted() -> None:
    hits = _retriever().search("试用期最长多久", top_k=3)
    assert hits
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert hits[0]["clause_id"] == "LCL-19"


def test_unrelated_question_still_empty() -> None:
    assert _retriever().search("离婚时财产怎么分割", top_k=3) == []
