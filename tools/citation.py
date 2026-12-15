"""引用校验（P5.2，幻觉抑制第三层：生成后校验）。

``verify_citation(answer, allowed_ids) -> {"valid": bool, "unknown_ids": [...]}``

- ``allowed_ids`` = 本次召回过的 ``clause_id`` 白名单（规则门预检索 + 模型工具检索的并集）；
- 答案里出现任何不在白名单内的条文编号（如 ``LCL-999``）→ ``valid=False``，
  ``unknown_ids`` 按首次出现顺序去重列出；
- 没引用条文编号的答案视为「无未知引用」（``valid=True``）——是否该答由上游
  规则门/提示词管，这一层只抓「引用了没检索到的条文」。

注意：这不是给模型调用的工具（模型看不见它），是答案生成后的校验函数；
因此不注册进 ``REGISTRY``，保持 ``@tool`` 的单参 ``args`` 约定不被破坏。
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List

from tools.registry import ToolRegistry

REGISTRY = ToolRegistry()

# 条文编号形如 LCL-19 / LAL-44 / RL-3 / LDR-27。
# 不用 \b：Python 正则里中文算 \w，答案里「依据LCL-19。」会没有词边界。
_CLAUSE_ID_RE = re.compile(r"(?<![A-Za-z0-9-])([A-Za-z]{2,4}-\d+)(?!\d)")


def verify_citation(answer: Any, allowed_ids: Iterable[str] | None) -> Dict[str, Any]:
    """校验答案里的条文编号是否都在本次召回白名单内。"""
    allowed = {
        str(item).strip().upper()
        for item in (allowed_ids or [])
        if str(item).strip()
    }
    text = "" if answer is None else str(answer)

    unknown_ids: List[str] = []
    seen = set()
    for match in _CLAUSE_ID_RE.finditer(text):
        clause_id = match.group(1).upper()
        if clause_id not in allowed and clause_id not in seen:
            unknown_ids.append(clause_id)
            seen.add(clause_id)

    return {"valid": not unknown_ids, "unknown_ids": unknown_ids}


__all__ = ["REGISTRY", "verify_citation"]
