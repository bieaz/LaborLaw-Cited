"""界面组件层。

界面里所有「长什么样」的决定都放这里，``app.py`` 只负责串联。
这样 P5 要加拒答卡片、P5.8 要加工具轨迹展开，只改本文件，不动主流程。

组件只做展示：不判断该不该拒答、不拼业务结论——那是 core 与 tools 的事。
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import streamlit as st


def render_answer(answer: str) -> None:
    """渲染正常回答。空回答不给白屏，给一句明确提示。"""
    text = (answer or "").strip()
    if not text:
        st.info("模型没有给出内容。可以把问题说得更具体一些，或检查后端配置。")
        return
    st.markdown(text)


def render_refusal(reason: str) -> None:
    """渲染「暂不回答」。

    和普通报错的区别：拒答是**设计好的结果**（没依据就不答），要给用户
    下一步怎么办；报错是事故，只解释原因。P5.4 会把它升级成带建议的卡片。
    """
    st.warning(f"**暂不回答**\n\n{reason or '未找到可依据的条文。'}", icon="⚠️")


def render_trace(trace: Optional[List[Dict[str, Any]]]) -> None:
    """渲染工具调用轨迹（P5.8 接入）。

    ``trace`` 每条形如 ``{"tool": "search_regulation", "args": {...}, "summary": "命中 3 条"}``。
    为空时**什么都不渲染**——P2 阶段还没有轨迹数据，界面必须和之前一模一样。
    """
    if not trace:
        return
    with st.expander(f"🔍 工具调用轨迹（{len(trace)} 次）", expanded=False):
        for index, step in enumerate(trace, start=1):
            tool = step.get("tool", "unknown")
            st.markdown(f"**{index}. `{tool}`**")
            args = step.get("args", {})
            st.caption(f"入参：{json.dumps(args, ensure_ascii=False, default=str)}")
            summary = step.get("summary")
            if summary:
                st.caption(f"结果：{summary}")


__all__ = ["render_answer", "render_refusal", "render_trace"]
