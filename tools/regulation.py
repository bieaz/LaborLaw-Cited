"""条文检索工具（P3 实现，本阶段只占位）。

计划落在这里的三个工具：

- ``search_regulation``（3.11）``query, top_k`` → ``{items, hint}``，检索为空返回 ``items: []`` 而不抛错
- ``get_clause``（3.12）``clause_id`` → 全文 + 效力状态，id 不存在返回 ``{error}``

硬约束（Q2）：**本模块不 import jieba、不自己打分**。
检索一律走 ``rag.`` 的接口，这样换检索方式（keyword → embedding）不用改工具。
"""

from __future__ import annotations

from tools.registry import ToolRegistry

REGISTRY = ToolRegistry()

__all__ = ["REGISTRY"]
