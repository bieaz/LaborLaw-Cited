"""检索器：抽象接口 + v1 关键词实现。

**为什么先有抽象再谈实现**：工具层只调 ``Retriever.search``，不知道底下是
关键词还是向量。将来 ``RETRIEVER=embedding`` 只要加一个子类，
``tools/regulation.py`` 一行都不用改——这就是计划里 Q2「换检索方式不改工具」的落点。

v1 为什么用关键词：30–40 条数据量下召回足够、结果可解释（能说清"为什么命中这条"）、
零额外依赖。向量库留到数据量上去再说，接口已经留好。
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, List

from rag.index import build_index, tokenize

# 检索返回值的字段契约（与 tools 层的约定，改动要同步 tests/test_retriever_contract.py）
RESULT_FIELDS = ("clause_id", "title", "text", "source", "effective_date", "score")


class Retriever(ABC):
    """检索器统一接口。工具层只依赖这一个方法。"""

    @abstractmethod
    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """返回 ``[{clause_id, title, text, source, effective_date, score}]``，按 score 降序。

        没有命中时返回 ``[]``，不抛异常——空结果是「库里没有」这一结论的载体。
        """


class KeywordRetriever(Retriever):
    """v1：jieba 分词 + 倒排表 + 覆盖率打分。零依赖、可解释、可调参。"""

    def __init__(self, clauses: Iterable[Dict[str, Any]]) -> None:
        self._clauses: List[Dict[str, Any]] = [dict(clause) for clause in clauses]
        self._by_id: Dict[str, Dict[str, Any]] = {
            clause["clause_id"]: clause for clause in self._clauses
        }
        self._index: Dict[str, Dict[str, int]] = build_index(self._clauses)

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if top_k <= 0 or not self._clauses:
            return []

        tokens = tokenize(query)
        if not tokens:
            return []

        # v1 打分：查询词覆盖率为主（raw / 2×词数），词频用 log 微调。
        # 3.6 再加「条款号精确匹配」与同义词表，权重也只改这一个函数。
        raw: Dict[str, float] = {}
        for token in set(tokens):
            for clause_id, tf in self._index.get(token, {}).items():
                raw[clause_id] = raw.get(clause_id, 0.0) + 1.0 + math.log1p(tf)

        budget = 2.0 * len(set(tokens))
        results: List[Dict[str, Any]] = []
        for clause_id, score in raw.items():
            clause = self._by_id[clause_id]
            results.append({
                "clause_id": clause_id,
                "title": clause.get("title", ""),
                "text": clause.get("text", ""),
                # 数据里叫 source_url，检索层对外统一叫 source（出处的值不变）
                "source": clause.get("source") or clause.get("source_url", ""),
                "effective_date": clause.get("effective_date", ""),
                "score": round(min(1.0, score / budget), 4),
            })

        results.sort(key=lambda item: (-item["score"], item["clause_id"]))
        return results[:top_k]

    def __len__(self) -> int:
        return len(self._clauses)


__all__ = ["RESULT_FIELDS", "Retriever", "KeywordRetriever"]
