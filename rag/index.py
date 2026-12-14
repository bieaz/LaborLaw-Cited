"""检索的文本处理：分词、可检索文本、倒排索引。

单独一层的原因：**建索引（loader 用）与查索引（retriever 用）必须共用同一个分词口径**。
放在一起，两边各写一份 jieba 调用，迟早出现「索引里是 试用期、查询里是 试用」的静默丢召回。
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List

import jieba

# 停用词：只在检索时丢弃，不影响数据本身
STOPWORDS = frozenset(
    """
    的 了 和 与 或 及 在 是 有 为 对 不 没 也 都 就 还 而 并 其 之 中 等
    我 你 他 她 它 我们 你们 他们 这 那 这个 那个 什么 怎么 怎样 如何 多少
    可以 能否 能 会 要 想 请 问 一下 一个 关于 如果 因为 所以 但是 吗 呢 吧 啊 呀
    时 时候 说 知道 觉得 应该 是否 以及 通过 根据 按照
    """.split()
)

# 只保留中文、英文、数字，标点与空白直接丢
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[a-z]+|\d+")


def tokenize(text: str) -> List[str]:
    """jieba 分词 + 去停用词 + 丢标点。"""
    tokens: List[str] = []
    for raw in jieba.lcut(str(text or "")):
        token = raw.strip().lower()
        if not token or token in STOPWORDS:
            continue
        if not _TOKEN_RE.fullmatch(token):
            continue
        tokens.append(token)
    return tokens


def searchable_text(clause: Dict[str, Any]) -> str:
    """一条条文拿去建索引的文本。标题重复两次，等于给标题加权。"""
    title = str(clause.get("title", ""))
    return f"{title} {title} {clause.get('text', '')}"


def build_index(clauses: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, int]]:
    """倒排表：``token -> {clause_id: 词频}``。

    条文级不切分——一条法条就是一个检索单元。切碎会让"第几款"脱离上下文，
    把本来完整的规范语句变成一堆碎片。
    """
    index: Dict[str, Dict[str, int]] = {}
    for clause in clauses:
        clause_id = clause["clause_id"]
        for token in tokenize(searchable_text(clause)):
            postings = index.setdefault(token, {})
            postings[clause_id] = postings.get(clause_id, 0) + 1
    return index


__all__ = ["STOPWORDS", "tokenize", "searchable_text", "build_index"]
