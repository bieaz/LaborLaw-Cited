"""日期与金额计算工具（P3 实现，本阶段只占位）。

计划落在这里的四个工具，**模型不许自己算**，一律调它们：

- ``calc_probation_limit``（3.13）``contract_months`` → 试用期上限（月）
- ``calc_severance``（3.14）``monthly_wage, years, local_3x_avg`` → 经济补偿（含三倍封顶、12 年上限）
- ``calc_overtime_pay``（3.15）``monthly_wage, workday_h, restday_h, holiday_h`` → 150%/200%/300% 三档
- ``calc_deadline``（3.16）``start_date, days, workday_only`` → 日期

硬约束（Q1）：只做计算与校验，不写"建议用户……"这类话；
非法入参一律返回 ``{"error": "..."}``，不把异常抛给上层。
"""

from __future__ import annotations

from tools.registry import ToolRegistry

REGISTRY = ToolRegistry()

__all__ = ["REGISTRY"]
