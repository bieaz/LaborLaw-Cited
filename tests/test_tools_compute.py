"""计算工具契约测试（P3.13–3.17）。

四个工具把「日期与金额」从模型手里拿走：模型只负责解释结果，不参与算术。
每个工具都守两条：

1. 参数合法时只返回结果字段，不给"建议用户……"这类话；
2. 参数非法（负数、0、非数字、坏日期字符串）一律返回 ``{"error": "..."}``，
   **不把异常抛到上层**（``registry.call`` 返回的始终是 JSON 字符串）。

运行：

    python -m pytest tests/test_tools_compute.py -q
"""

from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools import build_default_registry  # noqa: E402

TOOLS = (
    "calc_probation_limit",
    "calc_severance",
    "calc_overtime_pay",
    "calc_deadline",
)


@pytest.fixture(scope="module")
def registry():
    return build_default_registry()


def _call(registry, name: str, args: dict) -> dict:
    return json.loads(registry.call(name, args))


def _assert_error(registry, name: str, args: dict) -> None:
    out = _call(registry, name, args)
    assert "error" in out, f"{name}({args}) 应返回 error，实际 {out}"
    assert isinstance(out["error"], str) and out["error"]


# ---------------------------------------------------------------------------
# 注册与 schema
# ---------------------------------------------------------------------------

def test_compute_tools_registered_with_schema(registry) -> None:
    assert set(TOOLS) <= set(registry.names())

    assert set(registry.get("calc_probation_limit").parameters["properties"]) == {"contract_months"}

    sev_schema = registry.get("calc_severance").parameters
    sev = sev_schema["properties"]
    assert set(sev) == {"monthly_wage", "years", "local_3x_avg"}
    assert sev["monthly_wage"]["type"] == "number"
    assert sev["years"]["type"] == "number"
    assert sev["local_3x_avg"]["type"] == "number"
    # local_3x_avg 可不传，不能被 required 逼着模型编一个当地社平工资
    assert sev_schema["required"] == ["monthly_wage", "years"]

    ot_schema = registry.get("calc_overtime_pay").parameters
    ot = ot_schema["properties"]
    assert set(ot) == {"monthly_wage", "workday_h", "restday_h", "holiday_h"}
    assert all(v["type"] == "number" for v in ot.values())
    # 三档加班时长均可缺省（按 0 小时计），只有月工资必填
    assert ot_schema["required"] == ["monthly_wage"]

    dl_schema = registry.get("calc_deadline").parameters
    dl = dl_schema["properties"]
    assert set(dl) == {"start_date", "days", "workday_only"}
    assert dl["start_date"]["type"] == "string"
    assert dl["days"]["type"] == "integer"
    assert dl["workday_only"]["type"] == "boolean"
    assert dl_schema["required"] == ["start_date", "days"]


# ---------------------------------------------------------------------------
# 3.13 calc_probation_limit：按第十九条，与合同期限挂钩
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("months", "expected"),
    [
        (1, 0),      # 不满 3 个月：不得约定试用期
        (2.9, 0),
        (3, 1),      # 3 个月以上不满一年：≤ 1 个月
        (6, 1),
        (11.9, 1),
        (12, 2),     # 一年以上不满三年：≤ 2 个月
        (24, 2),
        (35.9, 2),
        (36, 6),     # 三年以上：≤ 6 个月
        (120, 6),
    ],
)
def test_probation_limit_boundaries(registry, months, expected) -> None:
    out = _call(registry, "calc_probation_limit", {"contract_months": months})
    assert "error" not in out
    assert out["max_probation_months"] == expected, (months, out)
    assert "LCL-19" in out["basis"]


def test_probation_limit_invalid(registry) -> None:
    for bad in (0, -1, -36, "abc", "", None, True):
        _assert_error(registry, "calc_probation_limit", {"contract_months": bad})
    _assert_error(registry, "calc_probation_limit", {})


# ---------------------------------------------------------------------------
# 3.14 calc_severance：第四十七条（年限折算 + 三倍封顶 + 12 年上限）
# ---------------------------------------------------------------------------

def test_severance_basic(registry) -> None:
    out = _call(registry, "calc_severance", {"monthly_wage": 8000, "years": 3})
    assert "error" not in out
    assert out["compensation_months"] == 3.0
    assert out["amount"] == 24000.0
    assert out["capped_by_3x"] is False
    assert out["capped_by_12_years"] is False


def test_severance_six_months_counts_as_one_year(registry) -> None:
    out = _call(registry, "calc_severance", {"monthly_wage": 8000, "years": 1.5})
    assert out["compensation_months"] == 2.0
    assert out["amount"] == 16000.0


def test_severance_under_six_months_is_half_month(registry) -> None:
    out = _call(registry, "calc_severance", {"monthly_wage": 8000, "years": 0.3})
    assert out["compensation_months"] == 0.5
    assert out["amount"] == 4000.0


def test_severance_whole_year_plus_short_remainder(registry) -> None:
    """3 年零 4 个月（不满 6 个月）→ 3.5 个月工资。"""
    out = _call(registry, "calc_severance", {"monthly_wage": 8000, "years": 3 + 4 / 12})
    assert out["compensation_months"] == 3.5
    assert out["amount"] == 28000.0


def test_severance_three_times_cap_and_twelve_year_cap(registry) -> None:
    """月工资高于当地社平三倍：基数按三倍、年限最高 12 年。"""
    out = _call(
        registry, "calc_severance",
        {"monthly_wage": 20000, "years": 15, "local_3x_avg": 12000},
    )
    assert out["capped_by_3x"] is True
    assert out["capped_by_12_years"] is True
    assert out["base_wage"] == 12000.0
    assert out["compensation_months"] == 12.0
    assert out["amount"] == 144000.0


def test_severance_cap_triggers_without_12_year_limit(registry) -> None:
    out = _call(
        registry, "calc_severance",
        {"monthly_wage": 20000, "years": 5, "local_3x_avg": 12000},
    )
    assert out["capped_by_3x"] is True
    assert out["capped_by_12_years"] is False
    assert out["amount"] == 60000.0


def test_severance_below_cap_no_limit(registry) -> None:
    """未超过三倍封顶线时按实际年限计（不触发 12 年上限）。"""
    out = _call(
        registry, "calc_severance",
        {"monthly_wage": 10000, "years": 15, "local_3x_avg": 12000},
    )
    assert out["capped_by_3x"] is False
    assert out["capped_by_12_years"] is False
    assert out["compensation_months"] == 15.0
    assert out["amount"] == 150000.0


def test_severance_with_none_local_avg(registry) -> None:
    """不传/传 null 当地三倍工资时不做封顶。"""
    out = _call(registry, "calc_severance", {"monthly_wage": 8000, "years": 2, "local_3x_avg": None})
    assert "error" not in out
    assert out["amount"] == 16000.0


def test_severance_invalid(registry) -> None:
    for bad in (0, -8000, "abc", None, True):
        _assert_error(registry, "calc_severance", {"monthly_wage": bad, "years": 3})
    for bad_years in (0, -1, "abc", None, True):
        _assert_error(registry, "calc_severance", {"monthly_wage": 8000, "years": bad_years})
    for bad_cap in (0, -100, "abc"):
        _assert_error(
            registry, "calc_severance",
            {"monthly_wage": 8000, "years": 3, "local_3x_avg": bad_cap},
        )
    _assert_error(registry, "calc_severance", {})


# ---------------------------------------------------------------------------
# 3.15 calc_overtime_pay：劳动法第四十四条 150% / 200% / 300%
# ---------------------------------------------------------------------------

def test_overtime_three_rates(registry) -> None:
    """月薪 8700 → 时薪 = 8700 / 21.75 / 8 = 50 元，三档好核对。"""
    out = _call(
        registry, "calc_overtime_pay",
        {"monthly_wage": 8700, "workday_h": 2, "restday_h": 1, "holiday_h": 1},
    )
    assert "error" not in out
    assert out["hourly_wage"] == 50.0
    assert out["workday_pay"] == 150.0      # 50 × 150% × 2h
    assert out["restday_pay"] == 100.0      # 50 × 200% × 1h
    assert out["holiday_pay"] == 150.0      # 50 × 300% × 1h
    assert out["total"] == 400.0


def test_overtime_each_bucket_independently(registry) -> None:
    only_holiday = _call(
        registry, "calc_overtime_pay",
        {"monthly_wage": 8700, "workday_h": 0, "restday_h": 0, "holiday_h": 2},
    )
    assert only_holiday["workday_pay"] == 0.0
    assert only_holiday["restday_pay"] == 0.0
    assert only_holiday["holiday_pay"] == 300.0
    assert only_holiday["total"] == 300.0


def test_overtime_total_equals_sum_of_rounded_buckets(registry) -> None:
    out = _call(
        registry, "calc_overtime_pay",
        {"monthly_wage": 8000, "workday_h": 2, "restday_h": 1, "holiday_h": 3},
    )
    assert "error" not in out
    total = round(out["workday_pay"] + out["restday_pay"] + out["holiday_pay"], 2)
    assert out["total"] == total
    assert out["total"] > 0


def test_overtime_invalid(registry) -> None:
    _assert_error(registry, "calc_overtime_pay",
                  {"monthly_wage": 0, "workday_h": 1, "restday_h": 0, "holiday_h": 0})
    _assert_error(registry, "calc_overtime_pay",
                  {"monthly_wage": -1, "workday_h": 1, "restday_h": 0, "holiday_h": 0})
    _assert_error(registry, "calc_overtime_pay",
                  {"monthly_wage": 8700, "workday_h": -1, "restday_h": 0, "holiday_h": 0})
    _assert_error(registry, "calc_overtime_pay",
                  {"monthly_wage": 8700, "workday_h": "abc", "restday_h": 0, "holiday_h": 0})
    # 三项加班时长全为 0：没有可算的加班
    _assert_error(registry, "calc_overtime_pay",
                  {"monthly_wage": 8700, "workday_h": 0, "restday_h": 0, "holiday_h": 0})
    _assert_error(registry, "calc_overtime_pay", {})


# ---------------------------------------------------------------------------
# 3.16 calc_deadline：自然日 / 工作日（仅跳过周六日）
# ---------------------------------------------------------------------------

def test_deadline_calendar_cross_month(registry) -> None:
    out = _call(registry, "calc_deadline",
                {"start_date": "2026-01-30", "days": 5, "workday_only": False})
    assert "error" not in out
    assert out["result_date"] == "2026-02-04"
    assert out["weekday"] == "星期三"


def test_deadline_calendar_cross_year(registry) -> None:
    out = _call(registry, "calc_deadline",
                {"start_date": "2026-12-30", "days": 5, "workday_only": False})
    assert "error" not in out
    assert out["result_date"] == "2027-01-04"
    assert out["weekday"] == "星期一"


def test_deadline_calendar_counts_weekend(registry) -> None:
    """自然日口径不跳周末：2026-12-18（周五）+1 天 = 周六 12-19。"""
    out = _call(registry, "calc_deadline",
                {"start_date": "2026-12-18", "days": 1, "workday_only": False})
    assert out["result_date"] == "2026-12-19"
    assert out["weekday"] == "星期六"


def test_deadline_workday_only_skips_weekend(registry) -> None:
    """2026-12-18（周五）起数 3 个工作日 → 跳过周末，落在 12-23（周三）。"""
    out = _call(registry, "calc_deadline",
                {"start_date": "2026-12-18", "days": 3, "workday_only": True})
    assert "error" not in out
    assert out["result_date"] == "2026-12-23"
    assert out["weekday"] == "星期三"


def test_deadline_workday_only_start_on_weekend(registry) -> None:
    """周六起算 1 个工作日 → 下周一 12-21。"""
    out = _call(registry, "calc_deadline",
                {"start_date": "2026-12-19", "days": 1, "workday_only": True})
    assert out["result_date"] == "2026-12-21"
    assert out["weekday"] == "星期一"


def test_deadline_defaults_to_calendar_days(registry) -> None:
    out = _call(registry, "calc_deadline", {"start_date": "2026-01-30", "days": 5})
    assert "error" not in out
    assert out["result_date"] == "2026-02-04"


def test_deadline_invalid(registry) -> None:
    for bad_date in ("2026/12/01", "2026-13-40", "明天", "", None, 20261215):
        _assert_error(registry, "calc_deadline",
                      {"start_date": bad_date, "days": 5, "workday_only": False})
    for bad_days in (0, -3, "abc", 1.5, None, True):
        _assert_error(registry, "calc_deadline",
                      {"start_date": "2026-12-18", "days": bad_days, "workday_only": False})
    _assert_error(registry, "calc_deadline",
                  {"start_date": "2026-12-18", "days": 5, "workday_only": "yes"})
    _assert_error(registry, "calc_deadline", {})


# ---------------------------------------------------------------------------
# 3.17 总检查：非法参数不把异常抛到上层
# ---------------------------------------------------------------------------

def test_all_invalid_calls_return_json_error_without_raising(registry) -> None:
    """经由 registry.call：任何非法入参都拿到 JSON 的 {error}，而不是 traceback。"""
    bad_calls = [
        ("calc_probation_limit", {"contract_months": -1}),
        ("calc_severance", {"monthly_wage": -1, "years": -1}),
        ("calc_overtime_pay", {"monthly_wage": 0}),
        ("calc_deadline", {"start_date": "not-a-date", "days": 0}),
        ("search_regulation", {"query": ""}),
        ("get_clause", {"clause_id": "LCL-999"}),
    ]
    for name, args in bad_calls:
        raw = registry.call(name, args)
        assert isinstance(raw, str), f"{name} 应返回 JSON 字符串"
        out = json.loads(raw)
        assert "error" in out, (name, out)


def test_compute_tools_do_not_raise_when_called_directly(registry) -> None:
    """直接调工具函数本身（绕过 registry.call）也只返回 {error}，不抛异常。"""
    from tools.compute import calc_probation_limit

    out = calc_probation_limit({"contract_months": -5})
    assert "error" in out
