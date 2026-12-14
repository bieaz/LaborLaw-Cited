"""界面组件（Streamlit）。

分工：``ui/`` 管「长什么样」，``agents/`` 管「怎么想」，``tools/`` 管「能做什么」。
新增组件也在本包下建模块，然后从这里导出。
"""

from __future__ import annotations

from ui.components import render_answer, render_refusal, render_trace

__all__ = ["render_answer", "render_refusal", "render_trace"]
