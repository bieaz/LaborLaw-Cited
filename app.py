"""项目骨架 · 前端界面

用 Streamlit 做最小可用的 Web 界面。对应课程第 08 讲的工具实作部分。

运行：

    streamlit run app.py
"""

from __future__ import annotations

import os
import sys

# 保证可以从项目根目录 import agents / tools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st  # noqa: E402

from agents.core import AgentError, build_agent  # noqa: E402
from tools import build_default_registry  # noqa: E402

st.set_page_config(page_title="期末大作业 · 智能体 Demo", page_icon="🤖", layout="wide")

st.title("🤖 智能体 Demo")
st.caption("期末大作业项目骨架 · 替换成你自己的业务逻辑")

# ---- 侧边栏配置 ----
with st.sidebar:
    st.header("配置")
    backend = st.selectbox(
        "Agent 后端",
        ["openai_compat", "ms_agent"],
        help="openai_compat：OpenAI 兼容端点 + 自管 function calling（依赖最少，推荐先用它跑通）；"
             "ms_agent：ModelScope-Agent 框架",
    )
    model = st.text_input("模型", value=os.getenv("MODEL_NAME", "qwen-max"))
    st.caption("API Key 从 .env 读取，不在界面上显示。")
    if st.button("清空对话"):
        st.session_state.messages = []

if "messages" not in st.session_state:
    st.session_state.messages = []

# ---- 智能体实例 ----
if "agent" not in st.session_state or st.session_state.get("_backend") != backend:
    registry = build_default_registry()
    try:
        st.session_state.agent = build_agent(backend=backend, registry=registry)
        st.session_state._backend = backend
    except Exception as exc:  # noqa: BLE001
        st.error(f"初始化失败：{exc}")
        st.session_state.agent = None

agent = st.session_state.get("agent")

with st.expander("可用工具", expanded=False):
    if agent:
        st.write(", ".join(agent.available_tools()))
    else:
        st.write("（智能体未初始化）")

# ---- 对话区 ----
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("输入你的问题，例如：帮我算一下 (128*3)/4"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        if agent is None:
            st.warning("智能体未初始化，请检查配置。")
        else:
            try:
                with st.spinner("思考中…"):
                    answer = agent.ask_with_tools(prompt)
                st.markdown(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except AgentError as exc:
                st.error(f"运行失败：{exc}")
            except Exception as exc:  # noqa: BLE001
                st.error(f"意外错误：{exc}")
