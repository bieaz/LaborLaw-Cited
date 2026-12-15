"""MS-Agent 工具适配：把项目自己的 ``ToolRegistry`` 暴露给 ms-agent 框架（P4 4.4/4.5）。

这一层只做「翻译」，不改业务：
- 框架的 ``ToolBase`` 要求实现 ``connect`` / ``_get_tools_inner`` / ``call_tool``；
- 框架加载 ``tools.plugins`` 时的实例化方式是 ``cls(config)``（单参数），
  所以 registry 必须在内部构建，不能从构造函数传进来；
- 暴露给模型的只有 6 个业务工具（``BUSINESS_TOOL_NAMES``），不含课程骨架的
  ``calculator`` / ``text_statistics``，避免模型绕过 ``calc_*`` 自己算金额。

换框架不改业务代码，指的 20 行就在这里。
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List

from ms_agent.llm.utils import Tool
from ms_agent.tools.base import ToolBase

# 兼容 ms-agent 以顶层模块方式导入本文件（import ms_tools）与作为包导入两种情形
try:
    from agents.core import BUSINESS_TOOL_NAMES
    from tools import ToolRegistry, build_default_registry
except ImportError:  # pragma: no cover - 仅在非常规导入路径下触发
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from agents.core import BUSINESS_TOOL_NAMES
    from tools import ToolRegistry, build_default_registry


class RegistryToolBox(ToolBase):
    """把项目自己的 ``ToolRegistry`` 暴露给 ms-agent 框架。"""

    SERVER = "labor_law"

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self._registry: ToolRegistry = build_default_registry()

    async def connect(self) -> None:
        return None

    def _visible_tools(self) -> List[Any]:
        allowed = set(BUSINESS_TOOL_NAMES)
        return [tool for tool in self._registry.all() if tool.name in allowed]

    async def _get_tools_inner(self) -> Dict[str, List[Tool]]:
        return {
            self.SERVER: [
                Tool(
                    tool_name=tool.name,
                    server_name=self.SERVER,
                    description=tool.description,
                    parameters=tool.parameters,
                )
                for tool in self._visible_tools()
            ]
        }

    async def call_tool(self, server_name: str, *, tool_name: str,
                        tool_args: dict) -> str:
        # registry.call 永远返回 JSON 字符串、不向框架抛异常（非法参数也是 {error}）
        return self._registry.call(tool_name, tool_args)


__all__ = ["RegistryToolBox"]
