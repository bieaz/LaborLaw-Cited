"""前端界面（Streamlit）

只做三件事：**收输入 → 调 agent → 调 render**。
任何"怎么回答"的判断都不许写在这里——这一层薄，改界面才不会碰业务。

运行：

    streamlit run app.py
"""

from __future__ import annotations

import os
import sys

# 保证可以从项目根目录 import agents / tools / ui
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st  # noqa: E402

from agents.core import (  # noqa: E402
    AgentConfig,
    AgentError,
    build_agent,
    load_dotenv,
)
from tools import build_default_registry  # noqa: E402
from ui.components import render_answer, render_refusal, render_trace  # noqa: E402

st.set_page_config(page_title="劳动法条文问答助手", page_icon="⚖️", layout="wide")

st.title("⚖️ 劳动法条文问答助手")
st.caption("期末大作业 · 行业法规 RAG（劳动法）· 回答标注条文出处，金额与日期由工具计算")

# .env 里的 MODEL_NAME 等要先加载，侧边栏默认值才与后端配置一致
load_dotenv()

BACKENDS = ["openai_compat", "ms_agent"]

# 消息按后端隔离：侧边栏切换后端时各看各的历史，互不清空
if "messages_by_backend" not in st.session_state:
    st.session_state.messages_by_backend = {name: [] for name in BACKENDS}

# ---- 侧边栏配置 ----
with st.sidebar:
    st.header("配置")
    backend = st.selectbox(
        "Agent 后端",
        BACKENDS,
        help="openai_compat：OpenAI 兼容端点 + 自管 function calling（依赖最少，推荐先用它跑通）；"
             "ms_agent：ModelScope-Agent 框架",
    )
    model = st.text_input("模型", value=os.getenv("MODEL_NAME", "qwen-max"))
    st.caption("API Key 从 .env 读取，不在界面上显示。")
    if st.button("清空对话"):
        # 只清当前后端，另一个后端的历史保留
        st.session_state.messages_by_backend[backend] = []

messages = st.session_state.messages_by_backend.setdefault(backend, [])

# ---- 智能体实例（按 后端 + 模型 重建，避免切了模型还用旧客户端）----
signature = (backend, model)
if st.session_state.get("_signature") != signature:
    registry = build_default_registry()
    try:
        st.session_state.agent = build_agent(
            backend=backend,
            registry=registry,
            config=AgentConfig(model=model),
        )
        st.session_state.agent_error = ""
    except Exception as exc:  # noqa: BLE001
        st.session_state.agent = None
        st.session_state.agent_error = str(exc)
    st.session_state._signature = signature

agent = st.session_state.get("agent")

with st.expander("可用工具", expanded=False):
    if agent:
        st.write(", ".join(agent.available_tools()))
    else:
        st.write("（智能体未初始化）")

# ---- 对话区 ----
for msg in messages:
    with st.chat_message(msg["role"]):
        if msg.get("refused"):
            render_refusal(msg["content"])
        else:
            st.markdown(msg["content"])
        render_trace(msg.get("trace"))

if prompt := st.chat_input("输入你的问题，例如：试用期最长可以多久？"):
    messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        answer = None
        refused = False
        trace = []
        if agent is None:
            answer = (
                st.session_state.get("agent_error")
                or "智能体未初始化，请检查 .env 里的 DASHSCOPE_API_KEY 与依赖安装。"
            )
            refused = True
            render_refusal(answer)
        else:
            try:
                with st.spinner("思考中…"):
                    answer = agent.ask_with_tools(prompt)
            except AgentError as exc:
                answer = str(exc)
                refused = True
                render_refusal(answer)
            except Exception as exc:  # noqa: BLE001
                st.error(f"意外错误：{exc}")
            else:
                trace = list(getattr(agent, "last_trace", []) or [])
                refused = bool(getattr(agent, "last_refused", False))
                if refused:
                    render_refusal(answer)
                else:
                    render_answer(answer)
                render_trace(trace)
        if answer is not None:
            messages.append({
                "role": "assistant",
                "content": answer,
                "refused": refused,
                "trace": trace,
            })
