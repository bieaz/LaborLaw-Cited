"""项目骨架 · 工具层（聚合入口）

本文件**只做 import 与合并，不含任何业务逻辑**。工具按域拆在四个模块里：

===================  ==========================================  ============
模块                 放什么                                      计划任务
===================  ==========================================  ============
``basic.py``         示例工具（calculator / text_statistics）   样板
``regulation.py``    条文检索与查询                              P3.11 / 3.12
``compute.py``       日期与金额计算（模型不许自己算）            P3.13–3.16
``citation.py``      引用校验（幻觉抑制第三层）                  P5.2
===================  ==========================================  ============

新增一个工具只有两步：

1. 在对应模块里写函数——唯一参数 ``args: dict``，docstring 首行写「什么时候调用我」，
   另起一行写「参数：名字（类型），说明」；
2. 加一个 ``@tool(REGISTRY)`` 装饰器。

**不要改本文件。** schema 由 docstring 生成，聚合由 :func:`build_default_registry` 自动完成
（这也是 Q4「加新能力改动文件数 ≤ 2」能成立的机制）。
"""

from __future__ import annotations

import importlib

from tools.registry import Tool, ToolError, ToolRegistry, tool

__all__ = ["Tool", "ToolError", "ToolRegistry", "tool", "build_default_registry"]

# 聚合顺序 = 模型看到的工具顺序（示例工具在前，业务工具在后）
_TOOL_MODULES = ("basic", "regulation", "compute", "citation")


def build_default_registry() -> ToolRegistry:
    """聚合各工具模块的注册表。只做 import + 合并。"""
    registry = ToolRegistry()
    for module_name in _TOOL_MODULES:
        module = importlib.import_module(f"tools.{module_name}")
        registry.merge(module.REGISTRY)
    return registry
