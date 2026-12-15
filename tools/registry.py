"""工具注册表与 ``@tool`` 装饰器。

这是工具层的**契约**所在：模型看到的工具名、描述、参数 schema 全部在这里生成。
业务工具不该自己拼 schema——一律写 docstring，让这个模块解析。

docstring 约定（五个字说清：**描述取首行，参数取「参数：」段**）::

    def search_regulation(args: Dict[str, Any]) -> Dict[str, Any]:
        \"\"\"按关键词检索劳动法条文。当用户问具体法条、赔偿标准时调用。

        参数：query（字符串），检索关键词，top_k（整数），返回条数，默认 3
        \"\"\"

生成出的 schema 等价于::

    {"type": "object",
     "properties": {"query": {"type": "string", "description": "检索关键词"},
                    "top_k": {"type": "integer", "description": "返回条数，默认 3"}},
     "required": ["query"]}

参数描述里写明「可选 / 可不传 / 选填 / 默认」= 该参数不进 ``required``。
不写这些标记的参数默认必填——没有标记的可选参数会被模型当成必填，
它就会自己编一个值塞进来（P3 联调时 ``local_3x_avg`` 被编成 24000 即此因）。

为什么不做类型反射：``get_type_hints`` 对 ``args: dict`` 拿不到内部字段，
真要支持就得给每个工具加 ``TypedDict`` 或 pydantic 模型——多 60 行代码，
而 schema 与 docstring 还会各写一份、迟早不一致。

为什么缺 docstring 直接抛 ``TypeError``：没有描述的工具体模型不会去调，
等于白注册；与其静默降级，不如在启动时就炸，问题暴露在最便宜的时刻。
"""

from __future__ import annotations

import inspect
import json
import re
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

    def __repr__(self) -> str:  # 便于调试时看清单
        return f"<Tool {self.name}>"


class ToolRegistry:
    """工具注册表。一个模块持有一个，聚合时用 :meth:`merge`。"""

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, func: Callable[[Dict[str, Any]], Any], name: Optional[str] = None,
                 description: Optional[str] = None,
                 parameters: Optional[Dict[str, Any]] = None) -> Callable:
        """注册一个工具。一般不用直接调用，用 :func:`tool` 装饰器。"""
        tool = Tool(
            func=func,
            name=name or func.__name__,
            description=description or (func.__doc__ or "").strip(),
            parameters=parameters or {"type": "object", "properties": {}},
        )
        self._tools[tool.name] = tool
        return func

    def merge(self, other: "ToolRegistry") -> "ToolRegistry":
        """把另一个注册表的工具并进来（同名覆盖，后注册者优先）。"""
        if other is self:
            return self
        self._tools.update(other._tools)
        return self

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

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools


# --------------------------------------------------------------------------
# docstring → JSON Schema
# --------------------------------------------------------------------------

# 「参数：」之后全部算参数区（含续行），直到文档结尾
_PARAM_SECTION = re.compile(r"参数\s*[:：]\s*(?P<body>.*)", re.S)

# 一个参数声明：名字（类型），描述由「本项结束到下一项开始」之间的文字推导
_PARAM_ITEM = re.compile(r"(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*[（(]\s*(?P<type>[^）)]{0,16})\s*[）)]")

_TYPE_ALIASES = {
    "字符串": "string", "文本": "string", "string": "string", "str": "string",
    "整数": "integer", "int": "integer", "integer": "integer",
    "数字": "number", "数值": "number", "浮点": "number", "number": "number", "float": "number",
    "布尔": "boolean", "bool": "boolean", "boolean": "boolean",
    "数组": "array", "列表": "array", "array": "array", "list": "array",
    "对象": "object", "字典": "object", "object": "object", "dict": "object",
}

_DESC_TRIM = " \t\r\n，,、；;。."

# 参数描述里出现任一标记 → 该参数可缺省（不进 required）
_OPTIONAL_MARKERS = ("可选", "可不传", "选填", "默认", "optional")


def _first_line(func: Callable[..., Any]) -> str:
    doc = inspect.cleandoc(func.__doc__ or "")
    return doc.strip().splitlines()[0].strip() if doc.strip() else ""


def _normalize_desc(raw: str) -> str:
    text = re.sub(r"\s+", " ", raw).strip(_DESC_TRIM)
    return text.rstrip(_DESC_TRIM)


def _is_optional(description: str) -> bool:
    """docstring 里怎么标可选：描述中出现「可选 / 可不传 / 选填 / 默认」等词。"""
    lowered = description.lower()
    return any(marker in lowered for marker in _OPTIONAL_MARKERS)


def _check_signature(func: Callable[..., Any]) -> None:
    """工具函数的唯一参数必须是 ``args``——统一调用口，不做关键字拆包。"""
    params = list(inspect.signature(func).parameters.values())
    if len(params) != 1 or params[0].name != "args":
        raise TypeError(
            f"工具函数 {func.__name__} 的签名必须是 (args: dict)，"
            f"实际是 ({', '.join(p.name for p in params)})"
        )


def _schema_from_docstring(func: Callable[..., Any]) -> Dict[str, Any]:
    """从 docstring 的「参数：」段生成 ``properties``。"""
    doc = inspect.cleandoc(func.__doc__ or "")
    if not doc.strip():
        raise TypeError(
            f"工具函数 {func.__name__} 缺少 docstring：模型的 schema 由 docstring 生成，"
            "没有描述的工具等于没注册（首行写用途，另起一行写「参数：」段）"
        )

    section = _PARAM_SECTION.search(doc)
    if section is None:
        return {}  # 有描述、无参数段 = 零参工具，合法

    body = section.group("body")
    items = list(_PARAM_ITEM.finditer(body))
    if not items:
        raise TypeError(
            f"工具函数 {func.__name__} 的「参数：」段没有可识别的声明，"
            "格式应为「参数：query（字符串），检索关键词」"
        )

    properties: Dict[str, Any] = {}
    for index, match in enumerate(items):
        name = match.group("name")
        raw_type = match.group("type").strip()
        json_type = _TYPE_ALIASES.get(raw_type.lower()) or _TYPE_ALIASES.get(raw_type)
        if json_type is None:
            raise TypeError(
                f"工具函数 {func.__name__} 的参数 {name} 类型 {raw_type!r} 不认识，"
                f"可用：{'、'.join(sorted(set(_TYPE_ALIASES)))}"
            )
        stop = items[index + 1].start() if index + 1 < len(items) else len(body)
        prop: Dict[str, Any] = {"type": json_type}
        desc = _normalize_desc(body[match.end():stop])
        if desc:
            prop["description"] = desc
        properties[name] = prop
    return properties


def tool(registry: ToolRegistry, name: Optional[str] = None,
         description: Optional[str] = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """把一个函数注册成工具，schema 由 docstring 的「参数：」段生成。

    用法::

        REGISTRY = ToolRegistry()

        @tool(REGISTRY)
        def get_clause(args):
            \"\"\"按编号取条文全文。

            参数：clause_id（字符串），如 "LCL-19"

        可选参数在描述里写「可选 / 可不传 / 默认」；没写的一律进 ``required``。
            \"\"\"
    """

    def _wrap(func: Callable[..., Any]) -> Callable[..., Any]:
        _check_signature(func)
        properties = _schema_from_docstring(func)
        required = [
            name
            for name, spec in properties.items()
            if not _is_optional(spec.get("description", ""))
        ]
        registry.register(
            func,
            name=name or func.__name__,
            description=description or _first_line(func),
            parameters={
                "type": "object",
                "properties": properties,
                "required": required,
            },
        )
        return func

    return _wrap


__all__ = ["ToolError", "Tool", "ToolRegistry", "tool"]
