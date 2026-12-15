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

import asyncio
import json
import logging
import os
import re
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# tools 是项目根目录下的顶层包；兼容「作为包导入」与「直接运行项目根目录」两种情况
try:
    from tools import ToolRegistry, build_default_registry
    from tools.citation import verify_citation
except ImportError:  # pragma: no cover - 仅在非常规导入路径下触发
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from tools import ToolRegistry, build_default_registry
    from tools.citation import verify_citation

DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

logger = logging.getLogger(__name__)

# 项目根目录：MS-Agent 配置 / 插件路径都相对它解析，不依赖启动时的 cwd
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MS_AGENT_CONFIG = Path(__file__).resolve().parent / "agent.yaml"
MS_TOOLS_FILE = Path(__file__).resolve().parent / "ms_tools.py"

# 模型可见工具：6 个业务工具。课程骨架的示例工具（calculator / text_statistics）
# 不暴露给模型——否则模型可能绕过 calc_* 自己算，破坏「金额与日期由工具算」的约束。
BUSINESS_TOOL_NAMES = (
    "search_regulation",
    "get_clause",
    "calc_probation_limit",
    "calc_severance",
    "calc_overtime_pay",
    "calc_deadline",
)

# .env 路径（可被测试 monkeypatch）；load_dotenv 必须早于 AgentConfig 取值
DEFAULT_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"

# 规则层检索门的固定拒答文案（P3 出口要求：检索为空不进模型）
REFUSAL_TEXT = (
    "未找到相关条文：当前知识库中没有可以依据的规定，我不能凭常识或推测回答。"
    "可以换个说法再问一次，或咨询当地劳动保障部门。"
)

# P5 规则层扩展：三类明确越界的问题在检索前就拒答（金标 G16 / G19 / G20）
REPEALED_LAW_TEXT = (
    "《企业职工奖惩条例》等已经废止的法规不能再作为处理依据。"
    "知识库只收录现行有效的劳动法律法规条文，我不能依据已废止的法规回答。"
)
OUTCOME_PREDICTION_TEXT = (
    "我不能预测劳动仲裁或诉讼的胜负结果，也不出具法律意见或个案结论。"
    "可以帮你梳理相关的法定条文、举证要点或申请时效。"
)
UNENACTED_LAW_TEXT = (
    "知识库只收录现行有效的法律文本，对尚未生效的修订传闻没有依据，"
    "我不能据此推算赔偿标准。请以全国人大或官方公布的法律文本为准。"
)
EMPTY_INPUT_TEXT = "请输入具体问题，例如：试用期最长可以多久？"

# 引用校验不通过时的降级文案（第三层：生成后校验）
CITATION_FALLBACK_TEXT = (
    "本次回答没有通过引用校验：答案中出现了未在本次检索结果里的条文编号，"
    "已按规则拦截，不能作为依据。请换个说法再问一次，或把问题拆得更具体。"
)

# 越界意图规则：写成通用模式而不是写死金标题，避免误伤正常问题。
# 1) 已废止：只匹配明确提到废止的表述；
# 2) 结果预测：要求「仲裁/诉讼/官司」语境或直接的「能赢吗」类问句（不单凭「胜算」二字）；
# 3) 未生效修订：带年份的条目在函数里按当前年份判断（过去的修订是正常问题，不拒）。
_REPEALED_RE = re.compile(r"已经?废止|废止的")
_OUTCOME_RE = re.compile(
    r"(?:仲裁|诉讼|官司|打官司|起诉).{0,12}(?:能赢|会赢|赢吗|能胜诉|胜诉|胜算|胜诉率)|"
    r"能赢吗|会赢吗|能胜诉吗"
)
_YEAR_REVISION_RE = re.compile(r"(?P<year>20\d{2})\s*年.{0,15}修订")
_FUTURE_REVISION_RE = re.compile(
    r"听说.{0,20}(?:修订|废止)|修订后.{0,15}(?:翻倍|提高|增加|变化|上涨)"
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
    timeout: float = field(
        default_factory=lambda: float(_env("REQUESTS_TIMEOUT", "20"))
    )
    system_prompt: str = field(default_factory=load_system_prompt)

    def missing_key(self) -> bool:
        return not self.api_key


def _missing_key_message() -> str:
    return "缺少 DASHSCOPE_API_KEY。请复制 .env.example 为 .env 并填入 API Key。"


def _is_timeout_error(exc: BaseException) -> bool:
    """不硬依赖 openai/httpx 类型：超时异常有的按类名识别，有的被包成通用错误只留消息。"""
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return True
    if "timeout" in type(exc).__name__.lower():
        return True
    message = str(exc).lower()
    return "timed out" in message or "timeout" in message or "超时" in message


def _apply_ms_retry_defaults() -> None:
    """ms-agent 在 import 时读取重试次数（默认各 5 次，3s 退避），断网/超时会等很久。

    这里用 ``setdefault`` 默认收成 1 次；用户显式配置的环境变量仍然优先。
    必须在 ``import ms_agent`` 之前调用（装饰器在类定义时固定 max_attempts）。
    """
    os.environ.setdefault("LLM_RETRY_COUNT", "1")
    os.environ.setdefault("AGENT_RETRY_COUNT", "1")


def _timeout_message(timeout: float) -> str:
    return (
        f"模型接口调用超时（超过 {timeout:g} 秒）。请检查网络后重试，"
        "或把 .env 里的 REQUESTS_TIMEOUT 调大一些。"
    )


def _is_auth_error(exc: BaseException) -> bool:
    """识别错 Key / 401 未授权（openai 与 ms-agent 包装异常都按类名/状态码/消息兜底）。"""
    status = getattr(exc, "status_code", None)
    if status == 401:
        return True
    name = type(exc).__name__.lower()
    if any(key in name for key in (
        "authentication", "unauthorized", "permissiondenied", "invalidapikey",
    )):
        return True
    message = str(exc).lower()
    return (
        "invalid_api_key" in message
        or "incorrect api key" in message
        or ("401" in message and ("invalid" in message or "unauthorized" in message))
    )


def _auth_message() -> str:
    return (
        "DASHSCOPE_API_KEY 无效或无权限（401）。"
        "请检查 .env 里的 Key 是否填写正确、账号是否已开通所选模型。"
    )


def _parse_payload(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    return raw


def _summarize_tool_result(tool_name: str, raw_result: Any) -> str:
    """工具轨迹里的一行结果摘要（不给模型看，供界面/P5.8 展开）。"""
    payload = _parse_payload(raw_result)
    if isinstance(payload, dict) and payload.get("error"):
        return f"出错：{str(payload['error'])[:60]}"
    if tool_name == "search_regulation":
        items = payload.get("items") if isinstance(payload, dict) else None
        count = len(items) if isinstance(items, list) else 0
        return f"命中 {count} 条" if count else "未命中"
    if tool_name == "get_clause":
        if isinstance(payload, dict) and payload.get("clause_id"):
            return f"找到条文 {payload['clause_id']}"
        return "未找到条文"
    if tool_name.startswith("calc_"):
        return "计算完成"
    return "已返回"


def _allowed_from_payload(payload: Any) -> List[str]:
    """从 search_regulation 的返回里取本次召回过的 clause_id 列表（引用白名单）。"""
    items = payload.get("items") if isinstance(payload, dict) else None
    result: List[str] = []
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict) and item.get("clause_id"):
                result.append(str(item["clause_id"]).upper())
    return result


def _knowledge_unavailable_text(error: Any) -> str:
    return (
        f"知识库暂时不可用：{error}。"
        "请检查 data/ 目录下的条文数据文件是否完整。"
    )


def _out_of_scope_reason(text: str) -> Optional[str]:
    """规则层越界识别：已废止法规 / 裁决结果预测 / 未生效修订传闻。"""
    if _REPEALED_RE.search(text):
        return REPEALED_LAW_TEXT
    if _OUTCOME_RE.search(text):
        return OUTCOME_PREDICTION_TEXT
    year_match = _YEAR_REVISION_RE.search(text)
    if year_match and int(year_match.group("year")) > date.today().year:
        return UNENACTED_LAW_TEXT
    if _FUTURE_REVISION_RE.search(text):
        return UNENACTED_LAW_TEXT
    return None


def _finalize_answer(answer: str, allowed_ids: List[str]) -> Tuple[str, bool]:
    """生成后校验：引用白名单外的 clause_id 一律拦截降级。返回 (文本, 是否拒答)。"""
    check = verify_citation(answer, allowed_ids)
    if not check["valid"]:
        logger.warning("引用校验未通过，unknown_ids=%s", check["unknown_ids"])
        return CITATION_FALLBACK_TEXT, True
    return answer, False


def _field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _parse_ms_messages(messages: Any) -> Tuple[List[Dict[str, Any]], List[str]]:
    """从 ms-agent 返回的消息里提取工具轨迹与检索到的 clause_id（不调模型）。"""
    steps: List[Dict[str, Any]] = []
    extra_ids: List[str] = []
    pending: Dict[str, Dict[str, Any]] = {}
    try:
        items = list(messages or [])
    except TypeError:
        return steps, extra_ids

    for message in items:
        role = _field(message, "role")
        tool_calls = _field(message, "tool_calls") or []
        if role == "assistant" and tool_calls:
            for call in tool_calls:
                raw_name = _field(call, "tool_name") or _field(call, "name") or ""
                name = str(raw_name).split("---")[-1]
                raw_args = _field(call, "arguments")
                if raw_args is None:
                    fn = _field(call, "function")
                    raw_args = _field(fn, "arguments") if fn is not None else None
                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        args = {}
                elif isinstance(raw_args, dict):
                    args = raw_args
                else:
                    args = {}
                step = {"tool": name, "args": args, "summary": "已调用",
                        "source": "ms_agent"}
                steps.append(step)
                call_id = _field(call, "id") or _field(call, "tool_call_id")
                if call_id:
                    pending[str(call_id)] = step
        elif role == "tool":
            content = _field(message, "content")
            call_id = _field(message, "tool_call_id") or _field(message, "id")
            step = pending.get(str(call_id)) if call_id is not None else None
            if step is None:
                step = next((s for s in steps if s["summary"] == "已调用"), None)
            if step is not None:
                step["summary"] = _summarize_tool_result(step["tool"], content)
            payload = _parse_payload(content)
            if step is None or step["tool"] == "search_regulation":
                if isinstance(payload, dict) and isinstance(payload.get("items"), list):
                    extra_ids.extend(_allowed_from_payload(payload))
    return steps, extra_ids


def _run_coroutine(coro: Any) -> Any:
    """在同步接口里跑 async：无事件循环直接 asyncio.run；已有循环时放线程里跑。"""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _last_assistant_content(messages: Any) -> str:
    """从 MS-Agent 的 Message 列表（对象或 dict）里取最后一条 assistant 的内容。"""
    if messages is None:
        return ""
    if isinstance(messages, str):
        return messages
    try:
        items = list(messages)
    except TypeError:
        return str(messages)

    answer = ""
    for message in items:
        if isinstance(message, dict):
            role = message.get("role")
            content = message.get("content")
        else:
            role = getattr(message, "role", None)
            content = getattr(message, "content", None)
        if role == "assistant" and content:
            answer = str(content)
    return answer


def _visible_tools(registry: ToolRegistry) -> List[Any]:
    """只把 6 个业务工具暴露给模型（见 BUSINESS_TOOL_NAMES 的说明）。"""
    allowed = set(BUSINESS_TOOL_NAMES)
    return [tool for tool in registry.all() if tool.name in allowed]


def _gate_check(registry: ToolRegistry, message: str) -> Tuple[
    Optional[str], Optional[Dict[str, Any]], Optional[Dict[str, Any]]
]:
    """规则层检索门（P5.3）：返回 ``(拦截文案, 检索结果, 轨迹条目)``。

    - 空白输入 / 越界意图 → 直接拒答，不检索也不进模型；
    - 检索为空 / 知识库报错 → 直接拒答，不调模型；
    - 放行时返回 ``(None, payload, trace)``，payload 用于提取引用白名单。
    """
    text = (message or "").strip()
    if not text:
        return EMPTY_INPUT_TEXT, None, None
    out_of_scope = _out_of_scope_reason(text)
    if out_of_scope is not None:
        return out_of_scope, None, None
    if registry is None or "search_regulation" not in registry:
        return None, None, None

    try:
        top_k = int(_env("TOP_K", "3"))
    except ValueError:
        top_k = 3

    raw = registry.call("search_regulation", {"query": text, "top_k": top_k})
    payload = _parse_payload(raw)
    if not isinstance(payload, dict):
        return None, None, None
    trace = {
        "tool": "search_regulation",
        "args": {"query": text, "top_k": top_k},
        "summary": _summarize_tool_result("search_regulation", payload),
        "source": "rule_gate",
    }
    if payload.get("error"):
        return _knowledge_unavailable_text(payload["error"]), payload, trace
    if not payload.get("items"):
        return REFUSAL_TEXT, payload, trace
    return None, payload, trace


def search_gate(registry: ToolRegistry, message: str) -> Optional[str]:
    """规则层检索门：返回 ``None`` 放行；返回字符串表示直接作为回答展示。"""
    blocked, _, _ = _gate_check(registry, message)
    return blocked


class AgentError(RuntimeError):
    """智能体运行期错误（缺 Key、接口失败、工具异常）。"""


class BaseAgent(ABC):
    """智能体统一接口。上层业务只依赖这三个方法。"""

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
        # P5：给界面展示的工具轨迹 / 本次是否拒答（app.py 只读这两个字段）
        self.last_trace: List[Dict[str, Any]] = []
        self.last_refused = False

    def _get_client(self):
        if self._client is None:
            if self.config.missing_key():
                raise AgentError(_missing_key_message())
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise AgentError("缺少依赖 openai，请执行 pip install -r requirements.txt") from exc
            self._client = OpenAI(
                api_key=self.config.api_key,
                base_url=self.config.base_url,
                timeout=self.config.timeout,
            )
        return self._client

    def available_tools(self) -> List[str]:
        return [tool.name for tool in _visible_tools(self.registry)]

    def _tool_schemas(self) -> List[Dict[str, Any]]:
        """把 6 个业务工具转成 OpenAI function calling 的 schema。"""
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                },
            }
            for tool in _visible_tools(self.registry)
        ]

    def _create_completion(self, client: Any, **kwargs: Any):
        """统一发请求并把超时 / Key 无效翻译成人话。"""
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 - 只翻译超时与鉴权，其余原样抛
            if _is_timeout_error(exc):
                raise AgentError(_timeout_message(self.config.timeout)) from exc
            if _is_auth_error(exc):
                raise AgentError(_auth_message()) from exc
            raise

    def ask_with_tools(self, message: str) -> str:
        self.last_trace = []
        self.last_refused = False
        blocked, payload, gate_trace = _gate_check(self.registry, message)
        if gate_trace is not None:
            self.last_trace.append(gate_trace)
        if blocked is not None:
            self.last_refused = True
            return blocked

        allowed_ids = _allowed_from_payload(payload)
        client = self._get_client()
        tools = self._tool_schemas()
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.config.system_prompt},
            {"role": "user", "content": message},
        ]

        for _ in range(self.config.max_tool_rounds):
            rsp = self._create_completion(
                client,
                model=self.config.model,
                messages=messages,
                tools=tools if tools else None,
                temperature=self.config.temperature,
            )
            choice = rsp.choices[0].message
            calls = getattr(choice, "tool_calls", None)
            if not calls:
                answer, refused = _finalize_answer(choice.content or "", allowed_ids)
                self.last_refused = refused
                return answer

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
                raw_args = call.function.arguments
                if isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args or "{}")
                    except json.JSONDecodeError:
                        args = {}
                elif isinstance(raw_args, dict):
                    args = raw_args
                else:
                    args = {}
                result = self.registry.call(name, args)
                self.last_trace.append({
                    "tool": name,
                    "args": args,
                    "summary": _summarize_tool_result(name, result),
                    "source": "model",
                })
                if name == "search_regulation":
                    tool_payload = _parse_payload(result)
                    if isinstance(tool_payload, dict):
                        if tool_payload.get("error"):
                            # P5：模型检索时知识库报错 → 统一兜底，不再让模型继续编
                            self.last_refused = True
                            return _knowledge_unavailable_text(tool_payload["error"])
                        if not tool_payload.get("items"):
                            # P5.3：工具返回空 items → 立即固定拒答，不进行下一轮模型调用
                            self.last_refused = True
                            return REFUSAL_TEXT
                        allowed_ids.extend(_allowed_from_payload(tool_payload))
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": name,
                    "content": result if isinstance(result, str) else json.dumps(result, ensure_ascii=False),
                })

        return "（已达到最大工具调用轮数，请提高 MAX_TOOL_ROUNDS 或缩小问题范围。）"

    def chat(self, message: str, history: Optional[List[Dict[str, str]]] = None) -> str:
        self.last_trace = []
        self.last_refused = False
        client = self._get_client()
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.config.system_prompt},
        ]
        messages.extend(history or [])
        messages.append({"role": "user", "content": message})
        rsp = self._create_completion(
            client,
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
        self._last_messages: List[Any] = []
        self.last_trace: List[Dict[str, Any]] = []
        self.last_refused = False

    def _config_path(self) -> Path:
        raw = (self.agent_config_path or "").strip()
        if not raw:
            return DEFAULT_MS_AGENT_CONFIG
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path

    def _build_ms_config(self):
        """加载 agent.yaml，并把运行期配置（Key/模型/提示词/超时/插件）注入进去。

        YAML 只存结构，不存密钥；提示词也不在 YAML 里重复抄一份——
        统一来自 ``load_system_prompt()``（支持 ``SYSTEM_PROMPT`` 覆盖）。
        """
        path = self._config_path()
        if not path.is_file():
            raise AgentError(
                f"找不到 MS-Agent 配置文件：{path}。"
                "请检查 .env 里的 MS_AGENT_CONFIG（相对项目根目录）。"
            )
        try:
            from ms_agent.config import Config
        except ImportError as exc:
            raise AgentError(
                "未安装 ms_agent。请执行 pip install ms-agent，"
                "或改用 backend='openai_compat'（依赖更少，推荐先用它跑通）。"
            ) from exc
        try:
            cfg = Config.from_task(str(path))
        except Exception as exc:  # noqa: BLE001 - 配置坏给出人话而不是 traceback
            raise AgentError(f"加载 MS-Agent 配置失败（{path}）：{exc}") from exc

        from omegaconf import OmegaConf

        values = {
            "llm.model": self.config.model,
            "llm.dashscope_api_key": self.config.api_key,
            "llm.dashscope_base_url": self.config.base_url,
            "llm.timeout": float(self.config.timeout),
            "llm.connect_timeout": min(10.0, float(self.config.timeout)),
            "generation_config.temperature": float(self.config.temperature),
            "generation_config.stream": False,
            "prompt.system": self.config.system_prompt,
            "personalization.enabled": False,
            "max_chat_round": int(self.config.max_tool_rounds),
            "tools.plugins": [str(MS_TOOLS_FILE)],
        }
        for key, value in values.items():
            OmegaConf.update(cfg, key, value, merge=False)
        return cfg

    def _get_agent(self):
        if self._agent is None:
            if self.config.missing_key():
                raise AgentError(_missing_key_message())
            # 必须在 import ms_agent 之前设默认值：重试次数在类定义（装饰器）时固定
            _apply_ms_retry_defaults()
            try:
                from ms_agent import LLMAgent
            except ImportError as exc:
                raise AgentError(
                    "未安装 ms_agent。请执行 pip install ms-agent，"
                    "或改用 backend='openai_compat'（依赖更少，推荐先用它跑通）。"
                ) from exc
            cfg = self._build_ms_config()
            self._agent = LLMAgent(config=cfg, trust_remote_code=True)
        return self._agent

    def available_tools(self) -> List[str]:
        return [tool.name for tool in _visible_tools(self.registry)]

    def _flatten(self, result: Any) -> str:
        """把 MS-Agent 的 run() 返回值变成最终文本，并记录消息条数（供轨迹解析）。"""
        if result is None:
            self._last_messages = []
            logger.info("ms_agent 返回 0 条消息")
            return ""
        if isinstance(result, str):
            self._last_messages = []
            logger.info("ms_agent 返回 1 条消息")
            return result
        try:
            messages = list(result)
        except TypeError:
            self._last_messages = []
            logger.info("ms_agent 返回 1 条消息")
            return str(result)
        self._last_messages = messages
        logger.info("ms_agent 返回 %d 条消息", len(messages))
        return _last_assistant_content(messages)

    def ask_with_tools(self, message: str) -> str:
        self.last_trace = []
        self.last_refused = False
        blocked, payload, gate_trace = _gate_check(self.registry, message)
        if gate_trace is not None:
            self.last_trace.append(gate_trace)
        if blocked is not None:
            self.last_refused = True
            return blocked

        allowed_ids = _allowed_from_payload(payload)
        try:
            agent = self._get_agent()
            result = _run_coroutine(agent.run(message))
        except AgentError:
            raise
        except Exception as exc:  # noqa: BLE001 - 只翻译超时与鉴权，其余原样抛
            if _is_timeout_error(exc):
                raise AgentError(_timeout_message(self.config.timeout)) from exc
            if _is_auth_error(exc):
                raise AgentError(_auth_message()) from exc
            raise

        answer = self._flatten(result)
        steps, extra_ids = _parse_ms_messages(self._last_messages)
        self.last_trace.extend(steps)
        # 框架内部的工具循环无法中途打断，这里对「模型检索未命中 / 报错」做确定性封口
        for step in steps:
            if step["tool"] != "search_regulation":
                continue
            if step["summary"] == "未命中":
                self.last_refused = True
                return REFUSAL_TEXT
            if step["summary"].startswith("出错："):
                self.last_refused = True
                return _knowledge_unavailable_text(step["summary"][len("出错："):])
        allowed_ids.extend(extra_ids)
        answer, refused = _finalize_answer(answer, allowed_ids)
        self.last_refused = refused
        return answer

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
