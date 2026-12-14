"""项目骨架 · 工具层

把「函数」包装成智能体可调用的工具，并统一成 OpenAI function calling 的 schema。

新增一个工具只要三步：

1. 在本文件里写一个普通函数（参数要有类型和默认值）；
2. 在 :func:`build_default_registry` 里用 ``registry.register(函数)`` 注册；
3. 在函数 docstring 里写清楚「什么时候该调用我」——模型靠它决定是否调用。

工具函数的第一个参数必须是 ``args: dict``，这样才能统一调用。
"""

from __future__ import annotations

import ast
import json
from typing import Any, Callable, Dict, List, Optional


class ToolError(RuntimeError):
    """工具执行失败（参数不对、外部接口挂了等）。"""


class Tool:
    """一个可被智能体调用的工具。"""

    def __init__(self, func: Callable[[Dict[str, Any]], Any], name: str,
                 description: str, parameters: Dict[str, Any]) -> None:
        self.func = func
        self.name = name
        self.description = description
        self.parameters = parameters

    def __call__(self, args: Dict[str, Any]) -> Any:
        try:
            return self.func(args)
        except Exception as exc:  # 工具出错不应该让整个智能体崩
            raise ToolError(f"工具 {self.name} 执行失败：{exc}") from exc

    def to_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """工具注册表。"""

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, func: Callable[[Dict[str, Any]], Any], name: Optional[str] = None,
                 description: Optional[str] = None,
                 parameters: Optional[Dict[str, Any]] = None) -> Callable:
        """注册一个工具。装饰器用法。"""

        tool = Tool(
            func=func,
            name=name or func.__name__,
            description=description or (func.__doc__ or "").strip(),
            parameters=parameters or {"type": "object", "properties": {}},
        )
        self._tools[tool.name] = tool
        return func

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def all(self) -> List[Tool]:
        return list(self._tools.values())

    def names(self) -> List[str]:
        return list(self._tools.keys())

    def call(self, name: str, args: Optional[Dict[str, Any]] = None) -> str:
        """调用工具，返回给模型看的文本。"""
        tool = self._tools.get(name)
        if tool is None:
            return json.dumps(
                {"error": f"工具 {name} 不存在", "available": self.names()},
                ensure_ascii=False,
            )
        try:
            result = tool(args or {})
        except ToolError as exc:
            return json.dumps({"error": str(exc)}, ensure_ascii=False)
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False, default=str)


# --------------------------------------------------------------------------
# 示例工具：在这里换成你自己的业务工具
# --------------------------------------------------------------------------

def calculator(args: Dict[str, Any]) -> Dict[str, Any]:
    """计算数学表达式。当用户要求算数、求值、百分比时调用。

    参数：expression（字符串），如 "2*3+1"
    """
    expression = str(args.get("expression", "")).strip()
    if not expression:
        raise ToolError("expression 不能为空")
    allowed = set("0123456789+-*/().%^ ")
    if not set(expression) <= allowed:
        raise ToolError("表达式含不支持的字符，只允许数字和 + - * / ( ) . % ^")
    if "^" in expression:
        expression = expression.replace("^", "**")
    expression = expression.replace("%", "/100*")
    try:
        # 安全求值：不用 eval 的任意代码执行
        result = _safe_eval(expression)
    except Exception as exc:
        raise ToolError(f"表达式无法计算：{exc}") from exc
    return {"expression": expression, "result": result}


def _safe_eval(expr: str) -> float:
    """只允许数字与四则运算的安全求值（不用 eval 的任意代码执行）。"""
    tree = ast.parse(expr, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return float(node.value)
            raise ToolError("表达式只允许数字")
        if isinstance(node, ast.UnaryOp):
            value = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return value
            if isinstance(node.op, ast.USub):
                return -value
        if isinstance(node, ast.BinOp):
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise ToolError("除数不能为 0")
                return left / right
            if isinstance(node.op, ast.Pow):
                if abs(left) > 1e6 or abs(right) > 100:
                    raise ToolError("幂运算数值过大")
                return left ** right
        raise ToolError("表达式只支持 + - * / ** 和括号")

    return _eval(tree)


def text_statistics(args: Dict[str, Any]) -> Dict[str, Any]:
    """统计一段文本的字符数、词数、行数。当用户要求统计文本篇幅时调用。

    参数：text（字符串）
    """
    text = str(args.get("text", ""))
    if not text:
        raise ToolError("text 不能为空")
    chinese = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    words = len(text.split())
    return {
        "字符数（含空格）": len(text),
        "字符数（不含空格）": len(text.replace(" ", "")),
        "中文字数": chinese,
        "英文词数": words,
        "行数": text.count("\n") + 1,
        "平均句长": round(len(text) / max(1, text.count("。") + text.count(".") + text.count("！") + text.count("?")), 2),
    }


def build_default_registry() -> ToolRegistry:
    """构造默认工具注册表。**在这里加你自己的工具。**"""
    registry = ToolRegistry()

    registry.register(
        calculator,
        name="calculator",
        description="计算数学表达式。当用户要求算数、求值、百分比时调用。",
        parameters={
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "要计算的表达式，如 2*3+1"},
            },
            "required": ["expression"],
        },
    )

    registry.register(
        text_statistics,
        name="text_statistics",
        description="统计一段文本的字符数、词数、行数。当用户要求统计文本篇幅时调用。",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "要统计的文本"},
            },
            "required": ["text"],
        },
    )

    return registry
