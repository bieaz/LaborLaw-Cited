"""条文检索与查询工具（3.11 / 3.12）。

两个工具只做「查」：

- ``search_regulation``：检索条文，返回 ``{items, hint}``；检索为空返回 ``items: []``，不抛错
- ``get_clause``：按 ``clause_id`` 取全文与效力状态；不存在返回 ``{error}``

硬约束（Q2）：**本模块不 import jieba、不自己打分**——检索一律走 ``rag.`` 的接口，
将来换检索方式（keyword → embedding）只需要改 ``rag/retriever.py``，本文件不动。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from rag.loader import load_clauses
from rag.retriever import KeywordRetriever
from tools.registry import ToolRegistry, tool

REGISTRY = ToolRegistry()

# 懒加载缓存：34 条数据加载+建索引约 20ms，但没必要每次工具调用都重建
_CACHE: Dict[str, Any] = {}


def _clauses() -> List[Dict[str, Any]]:
    if "clauses" not in _CACHE:
        _CACHE["clauses"] = load_clauses()
    return _CACHE["clauses"]


def _retriever() -> KeywordRetriever:
    if "retriever" not in _CACHE:
        _CACHE["retriever"] = KeywordRetriever(_clauses())
    return _CACHE["retriever"]


@tool(REGISTRY)
def search_regulation(args: Dict[str, Any]) -> Dict[str, Any]:
    """按关键词检索劳动法条文。当用户问具体法条、规则、赔偿标准或金额依据时调用。

    参数：query（字符串），检索关键词或用户原问题；top_k（整数），返回条数，默认 3
    """
    query = str(args.get("query") or "").strip()
    if not query:
        return {"error": "query 不能为空，请传入要检索的关键词或问题"}

    raw_top_k = args.get("top_k", 3)
    if raw_top_k is None:
        raw_top_k = 3
    if isinstance(raw_top_k, bool):
        return {"error": "top_k 必须是正整数"}
    if isinstance(raw_top_k, float) and not raw_top_k.is_integer():
        return {"error": "top_k 必须是正整数"}
    try:
        top_k = int(raw_top_k)
    except (TypeError, ValueError):
        return {"error": "top_k 必须是正整数"}
    if top_k <= 0:
        return {"error": "top_k 必须是正整数"}

    try:
        hits = _retriever().search(query, top_k=top_k)
    except Exception as exc:  # 知识库加载失败等 → error，不崩
        return {"error": f"检索失败：{exc}"}

    if not hits:
        return {
            "items": [],
            "hint": "未检索到相关条文：知识库中没有依据，请直接说明未找到，不得凭常识作答。",
        }

    items = [
        {
            "clause_id": hit["clause_id"],
            "title": hit["title"],
            "text": hit["text"],
            "source": hit["source"],
            "effective_date": hit["effective_date"],
            "score": hit["score"],
        }
        for hit in hits
    ]
    return {
        "items": items,
        "hint": f"共命中 {len(items)} 条；只能引用 items 中的 clause_id 作为出处，不得引用未出现的条文。",
    }


@tool(REGISTRY)
def get_clause(args: Dict[str, Any]) -> Dict[str, Any]:
    """按条文编号取条文全文与效力状态。当用户点名某一条或需要核对原文时调用。

    参数：clause_id（字符串），条文编号，如 "LCL-19"
    """
    clause_id = str(args.get("clause_id") or "").strip().upper()
    if not clause_id:
        return {"error": "clause_id 不能为空，如 LCL-19"}

    try:
        clauses = _clauses()
    except Exception as exc:
        return {"error": f"加载知识库失败：{exc}"}

    clause: Optional[Dict[str, Any]] = next(
        (c for c in clauses if str(c.get("clause_id", "")).upper() == clause_id),
        None,
    )
    if clause is None:
        return {
            "error": f"未找到条文 {clause_id}：知识库中没有该编号，不得编造条文内容"
        }

    expired_date = clause.get("expired_date")
    status = "现行有效" if not expired_date else f"已于 {expired_date} 失效"
    return {
        "clause_id": clause["clause_id"],
        "law": clause["law"],
        "article": clause["article"],
        "title": clause["title"],
        "text": clause["text"],
        "effective_date": clause["effective_date"],
        "expired_date": expired_date,
        "status": status,
        "source_url": clause["source_url"],
        "tags": clause["tags"],
    }


__all__ = ["REGISTRY", "search_regulation", "get_clause"]
