"""`@tool` 装饰器契约测试（P2.1：先写，此时必须失败）。

为什么先写测试：装饰器是后面六个业务工具的**唯一入口**，
它一旦把 schema 生成错，模型就永远调不对参数，而且错误会延迟到
P3 联调时才暴露。所以先把「注册进去长什么样」钉死。

约定（P2.2 实现时要满足这三条）：

1. 函数**唯一参数**必须是 ``args: dict``——统一调用口，不做类型反射；
2. schema 的 ``properties`` 由 docstring 的「参数：」段生成
   （``名字（类型）`` 逗号分隔）；``required`` = 没有「可选 / 可不传 / 默认」
   标记的参数——否则模型会把可选参数也当成必填，自己编一个值塞进来；
3. docstring 缺失、或签名不合约定 → 构造时抛 ``TypeError``，
   不允许「先注册一个描述为空的工具」这种静默降级。

运行：

    python -m pytest tests/test_tool_decorator.py -q
"""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools import ToolRegistry, tool  # noqa: E402


@pytest.fixture()
def registry() -> ToolRegistry:
    return ToolRegistry()


def test_registers_under_function_name(registry: ToolRegistry) -> None:
    """装饰后应出现在 registry.names()，且 schema 来自 docstring。"""

    def search_regulation(args):
        """按关键词检索劳动法条文。当用户问具体法条、赔偿标准时调用。

        参数：query（字符串），检索关键词
        """
        return {"items": [], "hint": "stub"}

    tool(registry)(search_regulation)

    assert "search_regulation" in registry.names()

    registered = registry.get("search_regulation")
    assert registered is not None
    assert registered.description.startswith("按关键词检索劳动法条文")

    schema = registered.parameters
    assert schema["type"] == "object"
    assert set(schema["properties"]) == {"query"}
    assert schema["properties"]["query"]["type"] == "string"
    assert schema["required"] == ["query"]


def test_multiple_params_keep_order_and_types(registry: ToolRegistry) -> None:
    """多参数按 docstring 声明顺序进入 schema，类型映射要正确。"""

    def calc_severance(args):
        """计算经济补偿金。当用户给出工资与工作年限时调用。

        参数：monthly_wage（数字），离职前 12 个月平均工资，years（整数），工作年限，capped（布尔），是否按三倍封顶
        """
        return {}

    tool(registry)(calc_severance)

    schema = registry.get("calc_severance").parameters
    assert list(schema["properties"]) == ["monthly_wage", "years", "capped"]
    assert schema["properties"]["monthly_wage"]["type"] == "number"
    assert schema["properties"]["years"]["type"] == "integer"
    assert schema["properties"]["capped"]["type"] == "boolean"
    assert schema["required"] == ["monthly_wage", "years", "capped"]


def test_optional_param_is_not_required(registry: ToolRegistry) -> None:
    """描述里带「可选 / 可不传 / 默认」的参数不进 required，但仍留在 properties。"""

    def calc_severance(args):
        """计算经济补偿金。当用户给出工资与工作年限时调用。

        参数：monthly_wage（数字），离职前 12 个月平均工资，years（数字），工作年限，local_3x_avg（数字），当地三倍平均工资，可不传
        """
        return {}

    tool(registry)(calc_severance)

    schema = registry.get("calc_severance").parameters
    assert set(schema["properties"]) == {"monthly_wage", "years", "local_3x_avg"}
    assert schema["required"] == ["monthly_wage", "years"]


def test_name_and_description_can_be_overridden(registry: ToolRegistry) -> None:
    """显式传 name/description 时以传入值为准（模型看到的名字可改）。"""

    def _impl(args):
        """内部实现，描述会被覆盖。

        参数：clause_id（字符串），条文编号
        """
        return {}

    tool(registry, name="get_clause", description="按编号取条文全文。")(_impl)

    assert registry.names() == ["get_clause"]
    assert registry.get("get_clause").description == "按编号取条文全文。"


def test_missing_docstring_raises_type_error(registry: ToolRegistry) -> None:
    """没有 docstring 就没有 schema，必须在注册时炸掉，而不是留到调用时。"""

    def no_doc(args):
        return {}

    with pytest.raises(TypeError):
        tool(registry)(no_doc)

    assert registry.names() == []


def test_signature_must_take_args_dict(registry: ToolRegistry) -> None:
    """参数不是 args: dict 的函数无法被统一调用，注册时应拒绝。"""

    def bad_signature(expression):
        """算数。

        参数：expression（字符串），表达式
        """
        return {}

    with pytest.raises(TypeError):
        tool(registry)(bad_signature)


def test_zero_arg_tool_is_allowed(registry: ToolRegistry) -> None:
    """有描述但没有「参数：」段 = 零参工具，合法（properties 为空）。"""

    def list_tags(args):
        """列出知识库现有的标签分类。"""
        return {"tags": []}

    tool(registry)(list_tags)

    schema = registry.get("list_tags").parameters
    assert schema["properties"] == {}
    assert schema["required"] == []


def test_decorated_tool_is_callable_through_registry(registry: ToolRegistry) -> None:
    """装饰器返回原函数，registry.call 能走通并返回给模型看的文本。"""

    def get_clause(args):
        """按编号取条文全文。当用户提到具体条款号时调用。

        参数：clause_id（字符串），如 "LCL-19"
        """
        return {"clause_id": args.get("clause_id", ""), "text": "试用期不得超过一个月"}

    decorated = tool(registry)(get_clause)
    assert decorated is get_clause

    out = registry.call("get_clause", {"clause_id": "LCL-19"})
    assert json.loads(out)["clause_id"] == "LCL-19"
