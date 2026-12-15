"""检索器：抽象接口 + v1 关键词实现（P3.6 打分增强版）。

**为什么先有抽象再谈实现**：工具层只调 ``Retriever.search``，不知道底下是
关键词还是向量。将来 ``RETRIEVER=embedding`` 只要加一个子类，
``tools/regulation.py`` 一行都不用改——这就是计划里 Q2「换检索方式不改工具」的落点。

v1 为什么用关键词：30–40 条数据量下召回足够、结果可解释（能说清"为什么命中这条"）、
零额外依赖。向量库留到数据量上去再说，接口已经留好。

P3.6 的三项打分规则（全在 ``search`` 里，换权重只动这一处）：

1. **关键词覆盖率**：命中的查询词越多分越高，词频用 ``log1p`` 微调；
2. **口语同义扩展**：查询里出现 ``SYNONYMS`` 的口语说法时，追加法条里的书面词一起查
   （如「拖欠工资」→ 拖欠 / 工资 / 劳动报酬）；
3. **条款号精确匹配加分**：查询里写了条号（``第三十九条`` / ``第47条``）或
   ``clause_id``（``LCL-14``）时，对应条文拿 0.6 基础分再加最多 0.4 内容分，
   其余条文最多 0.5——保证精确引用的条文排第一；写了库里不存在的条号（如第999条）返回 ``[]``。
"""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from rag.index import build_index, tokenize

# 检索返回值的字段契约（与 tools 层的约定，改动要同步 tests/test_retriever_contract.py）
RESULT_FIELDS = ("clause_id", "title", "text", "source", "effective_date", "score")

# 口语说法 → 法条书面词（用子串匹配查询原文；追加词会和原分词一起参与打分）
SYNONYMS: Dict[str, Tuple[str, ...]] = {
    "拖欠工资": ("拖欠", "工资", "劳动报酬"),
    "欠薪": ("拖欠", "工资", "劳动报酬"),
    "克扣工资": ("克扣", "工资"),
    "开除": ("辞退", "解除"),
    "炒鱿鱼": ("辞退", "解除"),
    "辞退": ("解除", "辞退"),
    "裁员": ("裁员", "经济性裁员", "裁减人员"),
    "社保": ("社会保险",),
    "五险一金": ("社会保险",),
    "经济补偿金": ("经济补偿",),
    "赔偿金": ("赔偿金", "经济补偿"),
    "竞业协议": ("竞业限制",),
    "年假": ("年休假",),
    "不签劳动合同": ("书面合同", "订立", "劳动合同"),
    "没签劳动合同": ("书面合同", "订立", "劳动合同"),
    "未签劳动合同": ("书面合同", "订立", "劳动合同"),
    "不签合同": ("书面合同", "订立"),
    "没签合同": ("书面合同", "订立"),
    "签合同": ("书面合同", "订立"),
    "辞职": ("解除",),
    "离职": ("解除", "终止"),
}

# 法规简称 → 数据里的 law 全称（用于把「劳动法第44条」限定到正确法规）
_LAW_ALIASES: Dict[str, str] = {
    "中华人民共和国劳动合同法": "中华人民共和国劳动合同法",
    "劳动合同法": "中华人民共和国劳动合同法",
    "中华人民共和国劳动法": "中华人民共和国劳动法",
    "劳动法": "中华人民共和国劳动法",
    "职工带薪年休假条例": "职工带薪年休假条例",
    "带薪年休假条例": "职工带薪年休假条例",
    "年休假条例": "职工带薪年休假条例",
    "中华人民共和国劳动争议调解仲裁法": "中华人民共和国劳动争议调解仲裁法",
    "劳动争议调解仲裁法": "中华人民共和国劳动争议调解仲裁法",
    "调解仲裁法": "中华人民共和国劳动争议调解仲裁法",
}

_ARTICLE_REF_RE = re.compile(r"第\s*([0-9]+|[零〇一二三四五六七八九十百千两]+)\s*条")
_CLAUSE_ID_REF_RE = re.compile(r"(?<![A-Z0-9])([A-Z]{2,4}-\d+)(?![0-9])")
_ARTICLE_STR_RE = re.compile(r"^第\s*([0-9]+|[零〇一二三四五六七八九十百千两]+)\s*条$")

_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}


def _parse_number(text: str) -> Optional[int]:
    """把 ``39`` / ``三十九`` / ``一百零七`` 解析成整数；解析不了返回 None。"""
    text = str(text or "").strip()
    if not text:
        return None
    if text.isdigit():
        return int(text)
    if any(ch not in _CN_DIGITS and ch not in _CN_UNITS for ch in text):
        return None
    total, current = 0, 0
    for ch in text:
        if ch in _CN_DIGITS:
            current = _CN_DIGITS[ch]
        else:
            unit = _CN_UNITS[ch]
            total += (current or 1) * unit
            current = 0
    return total + current


def _article_number(article: Any) -> Optional[int]:
    """「第十九条」→ 19。"""
    m = _ARTICLE_STR_RE.match(str(article or "").strip())
    return _parse_number(m.group(1)) if m else None


def _detect_law(text: str) -> Optional[str]:
    for alias in sorted(_LAW_ALIASES, key=len, reverse=True):
        if alias in text:
            return _LAW_ALIASES[alias]
    return None


class Retriever(ABC):
    """检索器统一接口。工具层只依赖这一个方法。"""

    @abstractmethod
    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """返回 ``[{clause_id, title, text, source, effective_date, score}]``，按 score 降序。

        没有命中时返回 ``[]``，不抛异常——空结果是「库里没有」这一结论的载体。
        """


class KeywordRetriever(Retriever):
    """v1：jieba 分词 + 倒排表 + 覆盖率打分 + 条款号精确匹配 + 口语同义扩展。"""

    def __init__(self, clauses: Iterable[Dict[str, Any]]) -> None:
        self._clauses: List[Dict[str, Any]] = [dict(clause) for clause in clauses]
        self._by_id: Dict[str, Dict[str, Any]] = {
            clause["clause_id"]: clause for clause in self._clauses
        }
        self._index: Dict[str, Dict[str, int]] = build_index(self._clauses)
        # 条号 → clause_id 列表：数据里每个条号唯一，中文条号在这里一次性解析
        self._ids_by_article: Dict[int, List[str]] = {}
        for clause in self._clauses:
            number = _article_number(clause.get("article"))
            if number is not None:
                self._ids_by_article.setdefault(number, []).append(clause["clause_id"])

    def _resolve_refs(self, query: str) -> Set[str]:
        """解析查询里的 clause_id 与「第X条」引用；不存在的引用不返回。"""
        found: Set[str] = set()
        for m in _CLAUSE_ID_REF_RE.finditer(query.upper()):
            clause_id = m.group(1).upper()
            if clause_id in self._by_id:
                found.add(clause_id)
        law = _detect_law(query)
        for m in _ARTICLE_REF_RE.finditer(query):
            number = _parse_number(m.group(1))
            if number is None:
                continue
            for clause_id in self._ids_by_article.get(number, []):
                if law is None or self._by_id[clause_id].get("law") == law:
                    found.add(clause_id)
        return found

    def _result(self, clause_id: str, score: float) -> Dict[str, Any]:
        clause = self._by_id[clause_id]
        return {
            "clause_id": clause_id,
            "title": clause.get("title", ""),
            "text": clause.get("text", ""),
            # 数据里叫 source_url，检索层对外统一叫 source（出处的值不变）
            "source": clause.get("source") or clause.get("source_url", ""),
            "effective_date": clause.get("effective_date", ""),
            "score": round(min(1.0, max(0.0, score)), 4),
        }

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        if top_k <= 0 or not self._clauses:
            return []

        text = str(query or "")
        tokens = tokenize(text)
        ref_ids = self._resolve_refs(text)
        has_ref = bool(_ARTICLE_REF_RE.search(text) or _CLAUSE_ID_REF_RE.search(text))
        if has_ref and not ref_ids:
            # 写了条号/编号但库里没有：不能拿别的条文凑数
            return []
        if not tokens and not ref_ids:
            return []

        # 口语同义扩展：短语子串命中就追加书面词
        terms: Set[str] = set(tokens)
        for phrase, expansions in SYNONYMS.items():
            if phrase in text:
                terms.update(expansions)

        # 关键词覆盖率（词频 log 微调）
        raw: Dict[str, float] = {}
        for term in terms:
            for clause_id, tf in self._index.get(term, {}).items():
                raw[clause_id] = raw.get(clause_id, 0.0) + 1.0 + math.log1p(tf)

        budget = 2.0 * len(terms)
        lexical: Dict[str, float] = (
            {cid: min(1.0, value / budget) for cid, value in raw.items()} if budget else {}
        )

        results: List[Dict[str, Any]] = []
        if ref_ids:
            # 精确引用：命中条号/编号的条文 0.6 + 0.4×内容分；其他条文最多 0.5
            for clause_id in set(lexical) | ref_ids:
                lexical_score = lexical.get(clause_id, 0.0)
                if clause_id in ref_ids:
                    score = 0.6 + 0.4 * lexical_score
                else:
                    score = 0.5 * lexical_score
                results.append(self._result(clause_id, score))
        else:
            for clause_id, lexical_score in lexical.items():
                results.append(self._result(clause_id, lexical_score))

        results.sort(key=lambda item: (-item["score"], item["clause_id"]))
        return results[:top_k]

    def __len__(self) -> int:
        return len(self._clauses)


__all__ = ["RESULT_FIELDS", "Retriever", "KeywordRetriever", "SYNONYMS"]
