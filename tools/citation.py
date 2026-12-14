"""引用校验工具（P5 实现，本阶段只占位）。

计划的唯一工具：

- ``verify_citation``（5.2）``answer, allowed_ids`` → ``{valid, unknown_ids}``
  只允许引用本次召回过的 ``clause_id``，白名单外的一律判为 ``unknown_ids``。

它是幻觉抑制第三层（生成后校验）：模型写完答案后复核一遍，
不过就降级成"未找到依据"，不靠提示词自觉。
"""

from __future__ import annotations

from tools.registry import ToolRegistry

REGISTRY = ToolRegistry()

__all__ = ["REGISTRY"]
