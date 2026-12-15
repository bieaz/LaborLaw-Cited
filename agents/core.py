"""项目骨架 · 智能体核心

本模块提供一个**双实现**的智能体，骨架开箱即可运行：

- ``OpenAICompatAgent``：用 ``openai`` SDK 走 DashScope OpenAI 兼容端点，
  自己管理 function calling 循环。**无需任何 Agent 框架**，依赖最少，
  对应课程第 07-08 讲的内容，最容易跑通。
- ``MsAgentAgent``：用 ``ms_agent.LLMAgent``（ModelScope-Agent / MS-Agent）。
  对应课程第 07 讲 Ch3 的框架部分。

两条路实现同一个 :class:`BaseAgent` 接口，**上层业务代码不用改**。
换实现只需要改 ``backend`` 一行。

首次使用请先复制 ``.env.example`` 为 ``.env`` 并填入 API Key。
"""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

# tools 是项目根目录下的顶层包；兼容「作为包导入」与「直接运行项目根目录」两种情况
try:
    from tools import ToolRegistry, build_default_registry
except ImportError:  # pragma: no cover - 仅在非常规导入路径下触发
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from tools import ToolRegistry, build_default_registry

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# .env 路径（可被测试 monkeypatch）；load_dotenv 必须早于 AgentConfig 取值
DEFAULT_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"

# 规则层检索门的固定拒答文案（P3 出口要求：检索为空不进模型）
REFUSAL_TEXT = (
    "未找到相关条文：当前知识库中没有可以依据的规定，我不能凭常识或推测回答。"
    "可以换个说法再问一次，或咨询当地劳动保障部门。"
)

# 提示词外置（P2.11）：业务语气与硬约束写在 markdown 里，改提示词不用改 Python
PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
DEFAULT_PROMPT_FILE = PROMPT_DIR / "system_v1.md"

# 文件被误删时的兜底：宁可少几条修辞，也不能让程序因为缺一个文件起不来
FALLBACK_SYSTEM_PROMPT = (
    "你是劳动法条文问答助手。回答必须基于检索到的条文，并标注 clause_id；"
    "检索不到依据时明确回答“未找到相关条文”，不得凭常识作答；"
    "禁止自行计算任何日期或金额，必须调用计算工具。"
)


def load_system_prompt() -> str:
    """读系统提示词，优先级：环境变量 ``SYSTEM_PROMPT`` > ``prompts/system_v1.md`` > 内置兜底。

    环境变量优先是为了 P7 排练时能现场换口吻（不用改文件）；
    文件优先于兜底是为了「提示词是产品的一部分」，留在仓库里可 diff、可评审。
    """
    override = os.getenv("SYSTEM_PROMPT", "").strip()
    if override:
        return override
    try:
        content = DEFAULT_PROMPT_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return FALLBACK_SYSTEM_PROMPT
    return content or FALLBACK_SYSTEM_PROMPT



def load_dotenv(path: Optional[str] = None) -> None:
    """极简 .env 加载（避免强依赖 python-dotenv）。

    已在环境里的**非空**变量优先（P7 现场用环境变量覆盖）；空字符串会被 .env 补上。
    """
    env_path = Path(path) if path else DEFAULT_ENV_FILE
    if not env_path.exists():
        return
    with open(env_path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if not os.environ.get(key):
                os.environ[key] = value


def _env(name: str, default: str = "") -> str:
    """读环境变量；没读到（或为空）时先补加载 .env 再读。

    这样无论 AgentConfig 在什么时机构造，都不会因为「load_dotenv 还没跑」
    拿到空 Key——P3 联调时 app.py 先构造 AgentConfig 导致首问必报缺 Key 的根因。
    """
    value = os.getenv(name)
    if not value:
        load_dotenv()
        value = os.getenv(name)
    return value or default


def _hydrate_config(config: "AgentConfig") -> "AgentConfig":
    """外部传入的 config 若缺 Key / base_url，就从环境补全（不覆盖非空值）。"""
    if not config.api_key:
        config.api_key = _env("DASHSCOPE_API_KEY", "")
    if not config.base_url:
        config.base_url = DEFAULT_BASE_URL
    return config


@dataclass
class AgentConfig:
    """智能体配置。全部来自环境变量（含 .env），不硬编码密钥。"""

    model: str = field(default_factory=lambda: _env("MODEL_NAME", "qwen-max"))
    api_key: str = field(default_factory=lambda: _env("DASHSCOPE_API_KEY", ""))
    base_url: str = field(
        default_factory=lambda: _env("DASHSCOPE_BASE_URL", DEFAULT_BASE_URL)
    )
    temperature: float = field(
        default_factory=lambda: float(_env("TEMPERATURE", "0.3"))
    )
    max_tool_rounds: int = field(
        default_factory=lambda: int(_env("MAX_TOOL_ROUNDS", "5"))
    )
    system_prompt: str = field(default_factory=load_system_prompt)

    def missing_key(self) -> bool:
        return not self.api_key


def search_gate(registry: ToolRegistry, message: str) -> Optional[str]:
    """规则层检索门：先检索，召回为空（或知识库不可用）就直接返回固定文案，不进模型。

    返回 ``None`` 表示放行；返回字符串表示直接作为回答展示。
    - 没有 ``search_regulation`` 工具的 registry 放行（不把通用 agent 绑死到业务）；
    - 空输入直接提示，不浪费一次模型调用。
    """
    text = (message or "").strip()
    if not text:
        return "请输入具体问题，例如：试用期最长可以多久？"
    if registry is None or "search_regulation" not in registry:
        return None

    try:
        top_k = int(_env("TOP_K", "3"))
    except ValueError:
        top_k = 3

    raw = registry.call("search_regulation", {"query": text, "top_k": top_k})
    if isinstance(raw, str):
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return None
    else:
        payload = raw
    if not isinstance(payload, dict):
        return None
    if payload.get("error"):
        return f"知识库暂时不可用：{payload['error']}"
    if not payload.get("items"):
        return REFUSAL_TEXT
    return None


class AgentError(RuntimeError):
    """智能体运行期错误（缺 Key、接口失败、工具异常）。"""


class BaseAgent(ABC):
    """智能体统一接口。上层业务只依赖这四个方法。"""

    name: str = "base"

    @abstractmethod
    def chat(self, message: str, history: Optional[List[Dict[str, str]]] = None) -> str:
        """单轮对话，返回最终文本。"""

    @abstractmethod
    def ask_with_tools(self, message: str) -> str:
        """带工具调用的一次完整问答（内部自行决定是否调用工具）。"""

    @abstractmethod
    def available_tools(self) -> List[str]:
        """返回可用工具名列表。"""


class OpenAICompatAgent(BaseAgent):
    """基于 OpenAI 兼容端点 + 自管 function calling 循环。

    这是课程第 07-08 讲演示过的写法，依赖最少，**推荐先用它跑通**。
    之后再迁移到 ``MsAgentAgent`` 也不影响业务代码。
    """

    name = "openai_compat"

    def __init__(self, config: Optional[AgentConfig] = None,
                 registry: Optional[ToolRegistry] = None) -> None:
        load_dotenv()
        self.config = _hydrate_config(config or AgentConfig())
        self.registry = registry or build_default_registry()
        self._client = None

    def _get_client(self):
        if self._client is None:
            if self.config.missing_key():
                raise AgentError(
                    "缺少 DASHSCOPE_API_KEY。请复制 .env.example 为 .env 并填入 API Key。"
                )
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise AgentError("缺少依赖 openai，请执行 pip install -r requirements.txt") from exc
            self._client = OpenAI(
                api_key=self.config.api_key,
                base_url=self.config.base_url,
            )
        return self._client

    def available_tools(self) -> List[str]:
        return self.registry.names()

    def _tool_schemas(self) -> List[Dict[str, Any]]:
        """把工具转成 OpenAI function calling 的 schema。"""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in self.registry.all()
        ]

    def ask_with_tools(self, message: str) -> str:
        blocked = search_gate(self.registry, message)
        if blocked is not None:
            return blocked
        client = self._get_client()
        tools = self._tool_schemas()
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.config.system_prompt},
            {"role": "user", "content": message},
        ]

        for _ in range(self.config.max_tool_rounds):
            rsp = client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                tools=tools if tools else None,
                temperature=self.config.temperature,
            )
            choice = rsp.choices[0].message
            calls = getattr(choice, "tool_calls", None)
            if not calls:
                return choice.content or ""

            messages.append({
                "role": "assistant",
                "content": choice.content or "",
                "tool_calls": [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        },
                    }
                    for call in calls
                ],
            })

            for call in calls:
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                result = self.registry.call(name, args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": name,
                    "content": result if isinstance(result, str) else json.dumps(result, ensure_ascii=False),
                })

        return "（已达到最大工具调用轮数，请提高 MAX_TOOL_ROUNDS 或缩小问题范围。）"

    def chat(self, message: str, history: Optional[List[Dict[str, str]]] = None) -> str:
        client = self._get_client()
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.config.system_prompt},
        ]
        messages.extend(history or [])
        messages.append({"role": "user", "content": message})
        rsp = client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
        )
        return rsp.choices[0].message.content or ""


class MsAgentAgent(BaseAgent):
    """基于 MS-Agent（``ms_agent.LLMAgent``）的实现。

    对应课程第 07 讲 Ch3「ModelScope-Agent 概述与系统架构」。

    注意：MS-Agent 1.x 用 YAML 配置驱动，依赖 ``ms-agent`` 包
    （``pip install ms-agent``）。本类做了一层薄封装，把它的返回值
    拉平成字符串，便于和 ``OpenAICompatAgent`` 互换。

    如果你的环境里没有 ``ms_agent``，构造函数会抛 :class:`AgentError`，
    提示改用 ``OpenAICompatAgent``——不会让整个程序崩掉。
    """

    name = "ms_agent"

    def __init__(self, config: Optional[AgentConfig] = None,
                 registry: Optional[ToolRegistry] = None,
                 agent_config_path: Optional[str] = None) -> None:
        load_dotenv()
        self.config = _hydrate_config(config or AgentConfig())
        self.registry = registry or build_default_registry()
        self.agent_config_path = agent_config_path or os.getenv("MS_AGENT_CONFIG", "")
        self._agent = None

    def _get_agent(self):
        if self._agent is None:
            try:
                from ms_agent import LLMAgent
            except ImportError as exc:
                raise AgentError(
                    "未安装 ms_agent。请执行 pip install ms-agent，"
                    "或改用 backend='openai_compat'（依赖更少，推荐先用它跑通）。"
                ) from exc
            kwargs: Dict[str, Any] = {}
            if self.agent_config_path:
                kwargs["config"] = self.agent_config_path
            self._agent = LLMAgent(**kwargs)
        return self._agent

    def available_tools(self) -> List[str]:
        return self.registry.names()

    def _flatten(self, result: Any) -> str:
        """把 MS-Agent 的消息列表压成纯文本。"""
        if result is None:
            return ""
        if isinstance(result, str):
            return result
        chunks: List[str] = []
        try:
            for message in result:
                content = getattr(message, "content", None)
                if content is None and isinstance(message, dict):
                    content = message.get("content")
                if content:
                    chunks.append(str(content))
        except TypeError:
            return str(result)
        return "\n".join(chunks) if chunks else str(result)

    def ask_with_tools(self, message: str) -> str:
        blocked = search_gate(self.registry, message)
        if blocked is not None:
            return blocked
        agent = self._get_agent()
        try:
            import asyncio
            result = asyncio.run(agent.run(message))
        except RuntimeError:
            # 已在事件循环里（例如 Streamlit 的情境）
            import asyncio
            result = asyncio.get_event_loop().run_until_complete(agent.run(message))
        return self._flatten(result)

    def chat(self, message: str, history: Optional[List[Dict[str, str]]] = None) -> str:
        return self.ask_with_tools(message)


def build_agent(backend: str = "openai_compat",
                config: Optional[AgentConfig] = None,
                registry: Optional[ToolRegistry] = None) -> BaseAgent:
    """工厂函数：按名字创建智能体。

    backend 可选 ``openai_compat``（默认，推荐）或 ``ms_agent``。
    """
    backend = (backend or "openai_compat").strip().lower()
    if backend in ("openai_compat", "openai", "compat"):
        return OpenAICompatAgent(config=config, registry=registry)
    if backend in ("ms_agent", "modelscope", "msagent"):
        return MsAgentAgent(config=config, registry=registry)
    raise AgentError(f"未知 backend：{backend}（可选 openai_compat / ms_agent）")
