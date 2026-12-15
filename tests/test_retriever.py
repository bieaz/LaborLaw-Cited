"""检索层行为测试（P3.5 索引性能 + P3.6 打分改进 + P3.8 金标集召回率）。

覆盖四件事：

1. 3.5：预热 jieba 后，34 条数据「加载 + 建索引」< 200ms；
2. 3.6：查询里带条款号（``第三十九条`` / ``第47条`` / ``LCL-14``）时，精确条文排第一；
3. 3.6：口语同义表达（拖欠工资 / 开除 / 社保 / 年假 / 不签劳动合同）能召回对应条文；
4. 3.8：C 交付的金标集 ``tests/cases/regression.yaml`` clear 8 条，top3 命中 ≥ 80%
   （clear 题对应的「应命中文」来自 C 交接卡，YAML 本身不存 expected_clause_id）。
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rag.index import tokenize  # noqa: E402
from rag.loader import load_clauses  # noqa: E402
from rag.retriever import KeywordRetriever  # noqa: E402

GOLD_CASES = Path(__file__).resolve().parent / "cases" / "regression.yaml"

# clear 8 条对应「应命中条文」，与 docs/开发日志/C-金标集交接卡 一致
CLEAR_EXPECTED = {
    "G01": {"LCL-19"},
    "G02": {"LCL-39"},
    "G03": {"LCL-46", "LCL-47"},
    "G04": {"LCL-10", "LCL-82"},
    "G05": {"LAL-44", "LCL-31"},
    "G06": {"LCL-24"},
    "G07": {"RL-3"},
    "G08": {"LCL-42"},
}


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


# ---------------------------------------------------------------------------
# 3.8 金标集召回率：clear 8 条 top3 命中 ≥ 80%
# ---------------------------------------------------------------------------

def _load_gold_cases():
    data = yaml.safe_load(GOLD_CASES.read_text(encoding="utf-8"))
    return data["cases"]


def test_gold_set_contract() -> None:
    """金标集可读、20 条、8/6/6、id 不重不漏；clear 对照的 clause_id 都在库里。"""
    cases = _load_gold_cases()
    assert len(cases) == 20
    assert [case["id"] for case in cases] == [f"G{i:02d}" for i in range(1, 21)]
    by_cat = {
        cat: [case for case in cases if case["category"] == cat]
        for cat in ("clear", "vague", "absent")
    }
    assert len(by_cat["clear"]) == 8
    assert len(by_cat["vague"]) == 6
    assert len(by_cat["absent"]) == 6

    expected_of = {"clear": "answer", "vague": "clarify", "absent": "refuse"}
    for case in cases:
        assert case["expected"] == expected_of[case["category"]], case["id"]
        if case["category"] == "clear":
            assert case["id"] in CLEAR_EXPECTED, f"{case['id']} 缺对照 clause_id"

    known = {clause["clause_id"] for clause in load_clauses()}
    for case_id, ids in CLEAR_EXPECTED.items():
        missing = ids - known
        assert not missing, f"{case_id} 对照的条文不在库里：{missing}"


def test_retrieval_recall_top3_at_least_80_percent(capsys) -> None:
    """3.8：clear 8 题中，期望条文出现在 top3 的比例 ≥ 80%，并打印真实百分比。"""
    retriever = _retriever()
    clear_cases = [case for case in _load_gold_cases() if case["category"] == "clear"]
    assert len(clear_cases) == 8

    hits = 0
    misses = []
    for case in clear_cases:
        returned = [hit["clause_id"] for hit in retriever.search(case["question"], top_k=3)]
        if CLEAR_EXPECTED[case["id"]] & set(returned):
            hits += 1
        else:
            misses.append(
                (case["id"], case["question"], sorted(CLEAR_EXPECTED[case["id"]]), returned)
            )

    rate = hits / len(clear_cases)
    with capsys.disabled():
        print(f"\n[3.8] clear top3 命中率：{hits}/{len(clear_cases)} = {rate:.0%}")
    assert rate >= 0.8, f"clear top3 命中率 {rate:.0%} < 80%；未命中：{misses}"
