# 劳动法条文问答助手（LaborLaw-Cited）

> 期末大作业 · 选题 6 行业法规 RAG（劳动法）
> 基于 ModelScope-Agent（`ms-agent==1.7.0`）+ DashScope（`qwen-max`）+ Streamlit

---

## 一、项目简介

「劳动法条文问答助手」是一个面向普通劳动者的劳动法咨询助手：用户用大白话提问，系统先从本地劳动法知识库检索条文，再让大模型依据检索到的条文回答，并用 `clause_id` 标明出处；涉及金额或日期时调用计算工具，模型不自己做算术；知识库里找不到依据时直接拒答，不凭常识编造。

项目同时提供两条智能体后端：`openai_compat`（自管 function calling 循环，依赖少、跑得快）与 `ms_agent`（ModelScope-Agent 框架，用来证明「基于框架」不是一句口号）。两者共享同一套工具层、检索层与界面，切换后端不改业务代码。

---

## 二、功能列表

### 必做功能

- [x] **条文检索问答**：问具体规则（如试用期、经济补偿、加班费）→ 先 `search_regulation` 检索本地 34 条条文 → 依据条文原文回答，标注 `clause_id` 与真实出处链接
- [x] **金额与日期计算**：经济补偿、加班费、试用期上限、期限推算 → 先检索依据，再调用 `calc_*` 工具计算，模型只解释结果
- [x] **无依据拒答**：编造条款（如「劳动法第 999 条」）、超范围（离婚）、已废止法规、裁决结果预测、未生效修订传闻 → 规则层直接拒答，不调用模型
- [x] **引用校验**：模型答案若出现本次检索结果之外的 `clause_id`，生成后校验会拦截并降级为拒答
- [x] **双后端切换**：侧边栏在 `openai_compat` 与 `ms_agent` 之间切换，各自保留消息历史

### 可选 / 加分功能

- [x] **工具调用轨迹**：每条回答下方可展开「工具调用轨迹」，看到调了哪个工具、入参、命中条数与来源（规则门预检索 / 模型调用 / 框架调用）
- [x] **拒答卡片**：拒答与异常都显示为带边框卡片，说明原因并给出下一步建议
- [x] **RAG 可扩展**：关键词检索与工具都按接口拆分，加一个新工具不改主流程（见第七节）

> 演示时请按「条文问答 → 金额计算 → 拒答」的顺序讲。

---

## 三、技术栈

| 层次 | 选型 | 版本 | 为什么选它 |
|---|---|---|---|
| 模型 | DashScope `qwen-max`（`MODEL_NAME` 可覆盖） | — | 课程指定可用模型；中文法条理解与工具调用稳定 |
| 智能体实现 | `openai_compat` + `ms_agent`（ModelScope-Agent） | `ms-agent==1.7.0`、`openai>=1.30,<2` | 双后端互为对照：一个依赖最少易跑通，一个证明框架接入；`openai` 必须 `<2`，否则与 ms-agent 的 httpx 超时类型冲突 |
| 工具层 | `tools/`：6 个业务工具 + `@tool` 注册表 | — | schema 由 docstring 生成，工具只做查/算/校验 |
| 检索 | `jieba` 关键词倒排 + 条号精确匹配 + 同义词扩展 | `jieba>=0.42.1` | 34 条数据下零额外依赖、可解释、可离线复现 |
| 前端 | Streamlit | `>=1.28`（实测 1.68.0） | 课程常用；`AppTest` 可对界面做无网络测试 |
| 测试 | `pytest` + Streamlit `AppTest` | `>=7.4` | 164 条测试覆盖工具、检索、配置、双后端、拒答、界面 |

---

## 四、环境准备与运行（**最重要的一节**）

> 下面全部是**不用任何启动脚本**的完整命令，照抄即可复现。仓库里的 `start.sh` / `start.bat` 只是同一套命令的便捷包装，README 与你自己的复现不依赖它们。

### 4.1 环境要求

| 项目 | 要求 |
|---|---|
| Python | 3.10+（本项目实测 Python 3.13.5） |
| 系统 | Windows / macOS / Linux 均可 |
| Git | 仅用于克隆仓库（也可以下载 ZIP） |
| 网络与账号 | 可访问 DashScope，并有自己的 `DASHSCOPE_API_KEY`（<https://bailian.console.aliyun.com/> 申请） |
| 其他 | 首次运行会联网下载 Python 依赖；知识库与测试均可离线运行 |

### 4.2 安装（完整命令，不使用脚本）

```bash
git clone https://github.com/bieaz/LaborLaw-Cited.git
cd LaborLaw-Cited
python -m venv .venv
```

激活虚拟环境（按你的终端选一种）：

```bash
# Git Bash（Windows）/ macOS / Linux
source .venv/Scripts/activate          # Windows Git Bash
source .venv/bin/activate              # macOS / Linux

# Windows PowerShell
.venv\Scripts\Activate.ps1

# Windows cmd
.venv\Scripts\activate.bat
```

安装依赖（激活后）：

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> 不想激活也可以直接调用虚拟环境里的 Python（效果相同）：
> Windows：`.venv\Scripts\python.exe -m pip install -r requirements.txt`
> macOS / Linux：`.venv/bin/python -m pip install -r requirements.txt`

### 4.3 配置

```bash
cp .env.example .env        # Windows cmd：copy .env.example .env
```

打开 `.env`，至少填写自己的 Key（其余可保持默认）：

```dotenv
DASHSCOPE_API_KEY=填你的 key
MODEL_NAME=qwen-max
```

> `.env` 已加入 `.gitignore`，**不要把真实 Key 提交到仓库**；仓库里只有 `.env.example`。

### 4.4 运行

激活虚拟环境后：

```bash
python -m streamlit run app.py
```

浏览器会自动打开（默认 <http://localhost:8501>）。若端口被占用，可换一个端口：

```bash
python -m streamlit run app.py --server.port 8502
```

不想激活时用虚拟环境解释器直接运行：

```bash
.venv/Scripts/python.exe -m streamlit run app.py     # Windows Git Bash
.venv\Scripts\python.exe -m streamlit run app.py     # Windows cmd / PowerShell
.venv/bin/python -m streamlit run app.py             # macOS / Linux
```

### 4.5 验证是否跑通（干净环境实测）

以下为执行人在全新虚拟环境按第 4.1–4.4 节操作的真实结果（执行人：赖俊浩（D）；日期：2026-12-15；环境：Windows 11 专业版 + Python 3.13.5）。

**① 测试**（`python -m pytest -q`，在干净环境内执行）：

```text
.........................................................................................
[3.8] clear top3 命中率：8/8 = 100%
.............................................................. [ 92%]
.............                                                   [100%]
164 passed in 11.71s
```

**② 启动**（`python -m streamlit run app.py`）：

```text
  You can now view your Streamlit app in your browser.

  Local URL: http://localhost:8501
  Network URL: http://10.178.151.242:8501
```

**③ 最小验证**：浏览器打开 Local URL，依次输入第六节 6.2 的三个问题，结果均与表中一致；再试一次空输入直接回车，界面不崩溃（4 条手工验证记录见 `docs/测试记录.md` 2.5 节）。

---

## 五、目录结构

```text
LaborLaw-Cited/
├── app.py                     # Streamlit 入口（收输入 → 调 agent → 渲染）
├── start.sh / start.bat       # 可选便捷启动脚本（不做环境准备，README 不依赖它）
├── requirements.txt           # 直接依赖
├── requirements.lock          # 本机实测的完整依赖版本快照（参考）
├── .env.example               # 环境变量模板（不含真实 Key）
├── agents/
│   ├── core.py                # 双后端智能体 + 规则门 + 引用校验降级 + 错误翻译
│   ├── agent.yaml             # MS-Agent 1.7.0 配置骨架（Key/提示词运行期注入）
│   ├── ms_tools.py            # ToolBase 适配：把 6 个业务工具接给 ms-agent
│   └── prompts/system_v1.md   # 系统提示词（四条硬约束 + 输出格式）
├── tools/
│   ├── registry.py            # @tool 装饰器与 schema 生成（可选参数标记）
│   ├── basic.py               # 课程骨架示例工具（不暴露给模型）
│   ├── regulation.py          # search_regulation / get_clause
│   ├── compute.py             # calc_probation_limit / calc_severance / calc_overtime_pay / calc_deadline
│   └── citation.py            # verify_citation 引用校验（非模型工具）
├── rag/
│   ├── loader.py              # 读取 data/*.json（校验 8 字段）
│   ├── index.py               # jieba 分词 + 倒排索引
│   └── retriever.py           # 关键词打分（条号精确匹配 + 同义词扩展）
├── ui/
│   └── components.py          # render_answer / render_refusal 卡片 / render_trace 轨迹
├── data/
│   ├── labor_law.json         # 劳动合同法 28 条
│   ├── labor_law_2.json       # 劳动法 3 条
│   ├── labor_law_3.json       # 职工带薪年休假条例 2 条
│   ├── labor_law_4.json       # 劳动争议调解仲裁法 1 条
│   └── schema.md              # 字段约定
├── tests/
│   ├── cases/regression.yaml  # 金标集 20 条（clear 8 / vague 6 / absent 6）
│   └── test_*.py              # 164 条测试
└── docs/
    ├── 开发日志/               # 各阶段开发日志与交接卡
    ├── 条文核对记录.md         # B 逐条核对签字
    ├── 缺陷清单.md             # 测试/试用问题记录
    ├── 测试记录.md             # 干净环境复跑记录（D·赖俊浩复跑）
    ├── 架构设计.md / AI协作披露.md / 演示答辩大纲.md / 演示讲稿.md / 立项提案.md
    ├── 已知局限与二次开发指南.md # 6.3 已知局限 + 第七节二次开发的完整版
    ├── 提交前自检清单.md       # 100 分制自检打勾
    └── 协作说明.md
```

---

## 六、使用指南（给用户看）

### 6.1 怎么用

1. 按第四节启动后，浏览器打开 <http://localhost:8501>；侧边栏可选 Agent 后端（默认 `openai_compat`，想验证框架切 `ms_agent`，首次响应约 15–20 秒）。
2. 在底部输入框用大白话提问，例如「试用期最长可以多久？」「我工作三年被裁员，月薪8000元，经济补偿怎么算？」。
3. 看回答：**结论** → **依据**（条文原文 + `clause_id` + 出处链接）→（需要时）**计算** → **提示**；回答下方可展开「工具调用轨迹」。
4. 知识库没有依据的问题会显示「暂不回答」卡片，并给出换问法的建议；侧边栏「清空对话」只清当前后端的历史。

### 6.2 输入输出示例

三问与演示口径一致（以下片段来自 2026-12-15 干净环境复跑的真实输出，措辞略有删节）：

| 输入 | 输出（片段） | 备注 |
|---|---|---|
| 试用期最长可以多久？ | **结论**：试用期的最长时限取决于劳动合同期限。对于三年以上固定期限和无固定期限的劳动合同，试用期不得超过六个月。**依据**：「三年以上固定期限和无固定期限的劳动合同，试用期不得超过六个月」；出处：中华人民共和国劳动合同法（flk 链接）`LCL-19`。**提示**：请补充劳动合同期限；同一用人单位与同一劳动者只能约定一次试用期。 | 检索条文并标注 `clause_id` 与出处 |
| 我工作三年被裁员，月薪8000元，经济补偿怎么算？ | **结论**：根据您的情况，经济补偿金为 24000 元。**依据**：`LCL-47` 第四十七条原文；出处：中华人民共和国劳动合同法（flk 链接）。**计算**：调用 `calc_severance(monthly_wage=8000, years=3)` → 经济补偿金 24000 元。**提示**：月工资高于当地上年度职工月平均工资三倍的，适用封顶规则。 | 金额由 `calc_*` 工具计算，模型只解释结果 |
| 劳动法第999条规定了什么？ | **暂不回答**：未找到相关条文——当前知识库中没有可以依据的规定，我不能凭常识或推测回答。可以换个说法再问一次，或咨询当地劳动保障部门。 | 规则层直接拒答，不调用模型，轨迹显示 `未命中` |

### 6.3 已知限制

> 完整版见 [`docs/已知局限与二次开发指南.md`](docs/已知局限与二次开发指南.md) 第一部分（含每条的边界、原因与影响）；下面是摘要。

- **检索方式**：关键词 + 条号精确匹配 + 手工同义词表（`jieba` 倒排），未使用向量/embedding；34 条数据下金标 clear 类 top3 召回 8/8 = 100%，但手册未覆盖的新口语表达可能漏召回。
- **知识库范围**：只收录 4 部法规 34 条现行条文（劳动合同法 28、劳动法 3、职工带薪年休假条例 2、劳动争议调解仲裁法 1）；超出范围会拒答。
- **单轮问答**：界面保留历史显示，但暂不把历史传给模型，不支持多轮追问；信息不全的问题（如未给月薪、合同期限）需要补充条件后重新提问。
- **拒答规则的边界**：规则层用通用关键词/正则识别「已废止 / 结果预测 / 未生效修订」等越界意图，极端表达可能误拒或漏拒；引用校验只检查 `clause_id` 是否在本次召回白名单内，不做语义级法条适用审查。
- **计算参数**：金额/日期计算依赖用户提供的月薪、工龄、合同期限等；地方社平工资、最低工资等地区差异需以当地公布为准，工具未内置地区数据。
- **响应时间**：`openai_compat` 约 8–12 秒/问，`ms_agent` 约 15–20 秒/问（框架开销）；默认单次请求超时 20 秒（`REQUESTS_TIMEOUT`），ms-agent 默认只重试 1 次。
- **其他**：无流式输出；`ms_agent` 终端 INFO 日志较多；本系统只提供条文解释与工具计算，不构成法律意见，不预测仲裁/诉讼结果。

---

## 七、二次开发指南

> 完整版见 [`docs/已知局限与二次开发指南.md`](docs/已知局限与二次开发指南.md) 第二部分（扩展点地图、四个完整示例、测试回归门、性能成本旋钮、部署注意、常见坑）；下面是三条最常用的路径。

### 7.1 加一个新工具

以「按累计工作年限算年休假天数」为例，工具函数唯一参数必须是 `args: dict`，schema 由 docstring 生成：

```python
# 例如写进 tools/compute.py（或新建 tools/annual_leave.py）
from tools.registry import ToolRegistry, tool

REGISTRY = ToolRegistry()


@tool(REGISTRY)
def count_annual_leave(args):
    """按累计工作年限计算年休假天数。当用户问年休假有几天时调用。

    参数：work_years（数字），累计工作年限（年）
    """
    years = float(args.get("work_years", 0))
    days = 5 if years < 10 else 10 if years < 20 else 15
    return {"work_years": years, "days": days}
```

然后在 `agents/core.py` 的 `BUSINESS_TOOL_NAMES` 里加上工具名，模型就能看到它（`openai_compat` 与 `ms_agent` 同时生效）；若新建了模块，再把模块名加进 `tools/__init__.py` 的 `_TOOL_MODULES`。参数描述里写「可选 / 可不传 / 默认」的参数不会进入 `required`。

### 7.2 换智能体后端

侧边栏可切换：

- `openai_compat`：OpenAI 兼容端点 + 自管 function calling 循环（依赖最少，**推荐先用它跑通**）
- `ms_agent`：ModelScope-Agent 框架（配置见 `agents/agent.yaml`，工具适配见 `agents/ms_tools.py`）

两条路实现同一个 `BaseAgent` 接口（`chat` / `ask_with_tools` / `available_tools`），**换后端不用改业务代码**。`ms_agent` 的 Key、模型名、温度、超时、轮数与系统提示词都由 `MsAgentAgent` 在运行期从 `AgentConfig` 与 `agents/prompts/system_v1.md` 注入，`agent.yaml` 不存密钥。

### 7.3 关键配置项（`.env`）

| 配置项 | 说明 | 默认值 |
|---|---|---|
| `DASHSCOPE_API_KEY` | 模型 API Key（必填） | 无 |
| `MODEL_NAME` | 模型名 | `qwen-max` |
| `DASHSCOPE_BASE_URL` | OpenAI 兼容端点 | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `TEMPERATURE` | 生成温度 | `0.3` |
| `MAX_TOOL_ROUNDS` | 单次问答最多工具轮数 | `5` |
| `SYSTEM_PROMPT` | 留空读 `agents/prompts/system_v1.md`，填了覆盖 | 空 |
| `RETRIEVER` / `TOP_K` | 检索实现名（当前 `keyword`）/ 每次召回条数 | `keyword` / `3` |
| `REQUESTS_TIMEOUT` | 单次模型请求超时（秒） | `20` |
| `MS_AGENT_CONFIG` | MS-Agent 配置路径（相对项目根） | `agents/agent.yaml` |
| `LLM_RETRY_COUNT` / `AGENT_RETRY_COUNT` | ms-agent 重试次数（默认被代码收成 1，可显式调大） | `1` |

---

## 八、测试

```bash
python -m pytest -q
```

预期最后看到：

```text
164 passed
```

以及检索召回率输出：

```text
[3.8] clear top3 命中率：8/8 = 100%
```

测试覆盖：数据加载（34 条唯一）、检索契约与召回率、六个业务工具与非法参数、`@tool` schema 与可选参数、提示词约束、配置加载顺序、双后端与错误提示、规则层拒答（金标 absent 6/6 拒绝、clear+vague 14/14 不误拦）、引用校验、拒答/轨迹界面（`AppTest`，不联网）。测试不需要真实 API Key（缺 Key / 模型客户端均用假对象替代）。

---

## 九、AI 协作披露（摘要）

完整版见 [`docs/AI协作披露.md`](docs/AI协作披露.md)：包含使用的 AI 工具与用途、代码占比量级、代表性协作案例（含「我否掉了 AI 什么」）、AI 出错案例与人工修正、以及与 `git log` 对应的贡献说明。

四名成员按交付物分工：关俊文（A）负责智能体、检索、工具、双后端与幻觉抑制等全部代码；王子豪（B）负责条文采集与逐条核对（`data/*.json`、`docs/条文核对记录.md`）；朱丰坤（C）负责金标集标注与缺陷复核（`tests/cases/regression.yaml`、`docs/缺陷清单.md`）；赖俊浩（D）负责文档校对、干净环境复跑与演示讲稿（`README.md`、`docs/测试记录.md`、`docs/演示讲稿.md`）。

---

## 十、参考与致谢

| 来源 | 用途 | 许可证 / 出处 |
|---|---|---|
| 国家法律法规数据库 | 34 条条文原文与 `source_url` | <https://flk.npc.gov.cn/>（官方公开数据） |
| ModelScope-Agent（ms-agent） | 智能体框架后端 | ModelScope 开源项目，`ms-agent==1.7.0` |
| 阿里云百炼 DashScope | 模型推理接口 | <https://bailian.console.aliyun.com/> |
| Streamlit | 前端界面与 `AppTest` | Apache-2.0 |

---

**项目成员**：关俊文（A）、王子豪（B）、朱丰坤（C）、赖俊浩（D）
**版本**：v2.0 **更新日期**：2026-12-15
