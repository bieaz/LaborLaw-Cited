"""检索层（RAG）。

三层，各管一件事：

- ``rag.index``     文本 → 分词 → 倒排索引（**全项目唯一**的分词口径）
- ``rag.loader``    数据进来：读 ``data/*.json`` → 校验 → 条文列表
- ``rag.retriever`` 查询出去：``Retriever`` 抽象 + ``KeywordRetriever``（v1）

边界（计划里的硬约束）：``tools/`` **不 import jieba**，也不自己算分；
分词与打分只在这里发生，换检索方式不改工具。
"""

from __future__ import annotations

from rag.index import build_index, tokenize
from rag.loader import DEFAULT_DATA_DIR, REQUIRED_FIELDS, load_clauses, validate_clauses
from rag.retriever import RESULT_FIELDS, KeywordRetriever, Retriever

__all__ = [
    "DEFAULT_DATA_DIR",
    "REQUIRED_FIELDS",
    "RESULT_FIELDS",
    "build_index",
    "tokenize",
    "load_clauses",
    "validate_clauses",
    "Retriever",
    "KeywordRetriever",
]
