"""示例工具：算数与文本统计。

保留它们的目的不是「有用」，而是**给业务工具当样板**——写法长什么样、
docstring 怎么写、出错怎么返回，看这两个就够。

真正的业务工具按域拆在：

- ``tools/regulation.py`` 条文检索与查询
- ``tools/compute.py``    日期与金额计算
- ``tools/citation.py``   引用校验

新增工具时**不要改** ``tools/__init__.py``：在本文件或对应模块里
写函数、加 ``@tool(REGISTRY)`` 即可，聚合是自动的。
"""

from __future__ import annotations

import ast
from typing import Any, Dict

from tools.registry import ToolError, ToolRegistry, tool

REGISTRY = ToolRegistry()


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


@tool(REGISTRY)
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
        result = _safe_eval(expression)
    except ToolError:
        raise
    except Exception as exc:
        raise ToolError(f"表达式无法计算：{exc}") from exc
    return {"expression": expression, "result": result}


@tool(REGISTRY)
def text_statistics(args: Dict[str, Any]) -> Dict[str, Any]:
    """统计一段文本的字符数、词数、行数。当用户要求统计文本篇幅时调用。

    参数：text（字符串），要统计的文本
    """
    text = str(args.get("text", ""))
    if not text:
        raise ToolError("text 不能为空")
    chinese = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    words = len(text.split())
    sentences = text.count("。") + text.count(".") + text.count("！") + text.count("?")
    return {
        "字符数（含空格）": len(text),
        "字符数（不含空格）": len(text.replace(" ", "")),
        "中文字数": chinese,
        "英文词数": words,
        "行数": text.count("\n") + 1,
        "平均句长": round(len(text) / max(1, sentences), 2),
    }


__all__ = ["REGISTRY", "calculator", "text_statistics"]
