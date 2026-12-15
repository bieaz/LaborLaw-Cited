"""日期与金额计算工具（3.13–3.16）。

四个工具，**模型不许自己算**，一律调它们：

- ``calc_probation_limit``（3.13）``contract_months`` → 试用期上限（月）
- ``calc_severance``（3.14）``monthly_wage, years, local_3x_avg`` → 经济补偿（含三倍封顶、12 年上限）
- ``calc_overtime_pay``（3.15）``monthly_wage, workday_h, restday_h, holiday_h`` → 150%/200%/300% 三档
- ``calc_deadline``（3.16）``start_date, days, workday_only`` → 日期

硬约束（Q1）：只做计算与校验，不写"建议用户……"这类话；
非法入参一律返回 ``{"error": "..."}``，不把异常抛给上层。
"""

from __future__ import annotations

import math
import re
from datetime import date, timedelta
from typing import Any, Dict, Optional

from tools.registry import ToolRegistry, tool

REGISTRY = ToolRegistry()

# 劳动法口径：月计薪天数 21.75、每日 8 小时（劳社部发〔2008〕3 号）
MONTHLY_PAID_DAYS = 21.75
DAILY_HOURS = 8

WEEKDAYS = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ---------------------------------------------------------------------------
# 参数校验小工具：失败抛 ValueError，由各工具统一转成 {"error": ...}
# ---------------------------------------------------------------------------

def _as_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} 必须是数字")
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str) and value.strip():
        try:
            number = float(value.strip())
        except ValueError:
            raise ValueError(f"{name} 必须是数字，实际是 {value!r}") from None
    else:
        raise ValueError(f"{name} 必须是数字")
    if math.isnan(number) or math.isinf(number):
        raise ValueError(f"{name} 不能是 NaN 或无穷大")
    return number


def _positive(value: Any, name: str) -> float:
    number = _as_number(value, name)
    if number <= 0:
        raise ValueError(f"{name} 必须大于 0")
    return number


def _non_negative(value: Any, name: str) -> float:
    number = _as_number(value, name)
    if number < 0:
        raise ValueError(f"{name} 不能为负数")
    return number


def _hours(args: Dict[str, Any], name: str) -> float:
    """加班小时数：不传 / 传 null / 空串按 0 处理（模型可以只报有加班的那一档）。"""
    value = args.get(name, 0)
    if value is None or (isinstance(value, str) and not value.strip()):
        return 0.0
    return _non_negative(value, name)


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} 必须是正整数")
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value) or not value.is_integer():
            raise ValueError(f"{name} 必须是正整数")
        result = int(value)
    elif isinstance(value, int):
        result = value
    elif isinstance(value, str) and value.strip():
        try:
            result = int(value.strip())
        except ValueError:
            raise ValueError(f"{name} 必须是正整数，实际是 {value!r}") from None
    else:
        raise ValueError(f"{name} 必须是正整数")
    if result <= 0:
        raise ValueError(f"{name} 必须大于 0")
    return result


def _as_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "是"):
            return True
        if lowered in ("false", "0", "否"):
            return False
    raise ValueError(f"{name} 必须是布尔值 true / false")


def _parse_date(value: Any, name: str) -> date:
    if not isinstance(value, str) or not _DATE_RE.match(value.strip()):
        raise ValueError(f"{name} 必须是 YYYY-MM-DD 格式的日期字符串，实际是 {value!r}")
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        raise ValueError(f"{name} 不是合法日期，实际是 {value!r}") from None


# ---------------------------------------------------------------------------
# 3.13 试用期上限（劳动合同法第十九条 / LCL-19）
# ---------------------------------------------------------------------------

@tool(REGISTRY)
def calc_probation_limit(args: Dict[str, Any]) -> Dict[str, Any]:
    """按劳动合同期限计算试用期法定上限（月）。当用户问试用期最长能约定多久时调用。

    参数：contract_months（数字），劳动合同期限（月），如 1 年=12、3 年=36
    """
    try:
        months = _positive(args.get("contract_months"), "contract_months")
    except ValueError as exc:
        return {"error": str(exc)}

    if months < 3:
        limit = 0
        rule = "劳动合同期限不满三个月的，不得约定试用期"
    elif months < 12:
        limit = 1
        rule = "劳动合同期限三个月以上不满一年的，试用期不得超过一个月"
    elif months < 36:
        limit = 2
        rule = "劳动合同期限一年以上不满三年的，试用期不得超过二个月"
    else:
        limit = 6
        rule = "三年以上固定期限和无固定期限的劳动合同，试用期不得超过六个月"

    shown = int(months) if months.is_integer() else round(months, 2)
    return {
        "contract_months": shown,
        "max_probation_months": limit,
        "rule": rule,
        "basis": "劳动合同法第十九条（LCL-19）",
    }


# ---------------------------------------------------------------------------
# 3.14 经济补偿（劳动合同法第四十七条 / LCL-47）
# ---------------------------------------------------------------------------

@tool(REGISTRY)
def calc_severance(args: Dict[str, Any]) -> Dict[str, Any]:
    """按工作年限和月工资计算解除劳动合同的经济补偿金（元）。当用户问被辞退或裁员能拿多少经济补偿时调用。

    参数：monthly_wage（数字），解除前 12 个月平均工资（元）；years（数字），在本单位工作年限（年）；local_3x_avg（数字），当地上年度职工月平均工资的三倍，可不传，只在月工资高于它时触发三倍封顶与 12 年上限
    """
    try:
        wage = _positive(args.get("monthly_wage"), "monthly_wage")
        years = _positive(args.get("years"), "years")
        raw_cap = args.get("local_3x_avg")
        cap_value: Optional[float] = None
        if raw_cap is not None and not (isinstance(raw_cap, str) and not raw_cap.strip()):
            cap_value = _positive(raw_cap, "local_3x_avg")
    except ValueError as exc:
        return {"error": str(exc)}

    # 第四十七条：每满一年一个月；六个月以上不满一年按一年；不满六个月按半个月
    full_years = int(years)
    remainder_months = (years - full_years) * 12
    if remainder_months >= 6 - 1e-9:
        units = float(full_years + 1)
    elif remainder_months > 1e-9:
        units = full_years + 0.5
    else:
        units = float(full_years)

    base_wage = wage
    capped_by_3x = False
    capped_by_12_years = False
    if cap_value is not None and wage > cap_value:
        base_wage = cap_value
        capped_by_3x = True
        if units > 12:
            units = 12.0
            capped_by_12_years = True

    amount = round(base_wage * units, 2)
    return {
        "monthly_wage": round(wage, 2),
        "years": years,
        "compensation_months": units,
        "base_wage": round(base_wage, 2),
        "amount": amount,
        "capped_by_3x": capped_by_3x,
        "capped_by_12_years": capped_by_12_years,
        "basis": "劳动合同法第四十七条（LCL-47）",
    }


# ---------------------------------------------------------------------------
# 3.15 加班费三档（劳动法第四十四条 / LAL-44）
# ---------------------------------------------------------------------------

@tool(REGISTRY)
def calc_overtime_pay(args: Dict[str, Any]) -> Dict[str, Any]:
    """按月工资和加班小时数计算加班费（元）。当用户问加班费怎么算、工作日/休息日/节假日加班各拿多少时调用。

    参数：monthly_wage（数字），月工资（元）；workday_h（数字），工作日延长工作时间的工时（小时），可不传，默认 0；restday_h（数字），休息日加班工时（小时），可不传，默认 0；holiday_h（数字），法定节假日加班工时（小时），可不传，默认 0
    """
    try:
        wage = _positive(args.get("monthly_wage"), "monthly_wage")
        workday_h = _hours(args, "workday_h")
        restday_h = _hours(args, "restday_h")
        holiday_h = _hours(args, "holiday_h")
    except ValueError as exc:
        return {"error": str(exc)}

    if workday_h + restday_h + holiday_h <= 0:
        return {"error": "加班时长合计必须大于 0：workday_h、restday_h、holiday_h 至少一项 > 0"}

    hourly = wage / MONTHLY_PAID_DAYS / DAILY_HOURS
    workday_pay = round(hourly * 1.5 * workday_h, 2)
    restday_pay = round(hourly * 2.0 * restday_h, 2)
    holiday_pay = round(hourly * 3.0 * holiday_h, 2)
    total = round(workday_pay + restday_pay + holiday_pay, 2)

    return {
        "monthly_wage": round(wage, 2),
        "hourly_wage": round(hourly, 2),
        "workday_h": workday_h,
        "restday_h": restday_h,
        "holiday_h": holiday_h,
        "workday_pay": workday_pay,
        "restday_pay": restday_pay,
        "holiday_pay": holiday_pay,
        "total": total,
        "basis": "劳动法第四十四条（LAL-44）；月计薪天数 21.75、每日 8 小时",
    }


# ---------------------------------------------------------------------------
# 3.16 日期推算（起算日当天不计，从次日起数）
# ---------------------------------------------------------------------------

@tool(REGISTRY)
def calc_deadline(args: Dict[str, Any]) -> Dict[str, Any]:
    """从起算日推算若干天后的日期。当用户问提前 30 天通知到哪天、某期限几号到期时调用。

    参数：start_date（字符串），起算日，格式 YYYY-MM-DD，当天不计；days（整数），要推的天数；workday_only（布尔），true 只数工作日（跳过周六日），默认 false 按自然日
    """
    try:
        start = _parse_date(args.get("start_date"), "start_date")
        days = _positive_int(args.get("days"), "days")
        raw_flag = args.get("workday_only", False)
        workday_only = _as_bool(False if raw_flag is None else raw_flag, "workday_only")
    except ValueError as exc:
        return {"error": str(exc)}

    if workday_only:
        current = start
        remaining = days
        while remaining > 0:
            current += timedelta(days=1)
            if current.weekday() < 5:  # 周一~周五
                remaining -= 1
        note = "起算日当天不计，从次日开始数；工作日口径只跳过周六日，未扣除法定节假日与调休"
    else:
        current = start + timedelta(days=days)
        note = "起算日当天不计，从次日开始数；自然日口径含周末"

    return {
        "start_date": start.isoformat(),
        "days": days,
        "workday_only": workday_only,
        "result_date": current.isoformat(),
        "weekday": WEEKDAYS[current.weekday()],
        "note": note,
    }


__all__ = [
    "REGISTRY",
    "calc_probation_limit",
    "calc_severance",
    "calc_overtime_pay",
    "calc_deadline",
]
