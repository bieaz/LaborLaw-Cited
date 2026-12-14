# 【项目名称】

> **这是骨架自带的项目骨架，请按主文件《期末大作业.md》与版型说明改造成你自己的项目。**
> **要求**：老师会**照着这份文档在自己的机器上跑你的项目**，跑不起来会直接扣「文档完整性」。
> **写完删掉所有说明文字**（灰色引用块与「说明：」行），保留结构。

---

## 一、项目简介

【3-5 句话：做什么、给谁用、核心特点。用大白话，不要抄 PPT。】

---

## 二、功能列表

### 必做功能

- [ ] 【功能 1：用户输入什么 → 系统做什么 → 输出什么】
- [ ] 【功能 2】
- [ ] 【功能 3】

### 可选 / 加分功能

- [ ] 【功能 4：创新点，注明对应加分项】

> 演示时请按这个顺序讲。

---

## 三、技术栈

| 层次 | 选型 | 版本 | 为什么选它 |
|---|---|---|---|
| 模型 | 【如 qwen-max via DashScope】 | 【】 | 【】 |
| 智能体实现 | 【openai_compat / ms_agent】 | 【】 | 【】 |
| 工具层 | 【骨架自带 tools/，已扩展】 | 【】 | 【】 |
| 前端 | 【Streamlit】 | 【】 | 【】 |
| 其他 | 【】 | 【】 | 【】 |

---

## 四、环境准备与运行（**最重要的一节**）

### 4.1 环境要求

| 项目 | 要求 |
|---|---|
| Python | 3.10+ |
| 系统 | 【macOS / Linux / Windows】 |
| 其他依赖 | 【如需联网调用 DashScope】 |

### 4.2 安装

```bash
git clone 【仓库地址】
cd 【仓库名】

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 4.3 配置

```bash
cp .env.example .env
```

编辑 `.env`，填入自己的 API Key：

```
DASHSCOPE_API_KEY=填你的key
MODEL_NAME=qwen-max
```

> ⚠️ **不要把真实 key 提交到仓库**。`.env` 已加入 `.gitignore`，仓库里只有 `.env.example`。

### 4.4 运行

```bash
streamlit run app.py
```

浏览器会自动打开（默认 http://localhost:8501）。

### 4.5 验证是否跑通

【贴一段真实的运行输出或一张截图，方便老师对照。例如：

```
帮我算一下 (128*3)/4
→ 计算结果是 96.0。
```
】

---

## 五、目录结构

```
【项目名】/
├── app.py                 # Streamlit 入口
├── agents/
│   ├── core.py            # 智能体核心（两种后端可切换）
│   └── agent.yaml         # 【若用 ms_agent 后端则需要】
├── tools/
│   └── __init__.py        # 工具层：在这里加你的业务工具
├── tests/
│   └── test_tools.py      # 测试
├── docs/
│   ├── 架构设计.md         # 提交物 2
│   └── AI协作披露.md       # 提交物 5
├── .env.example
├── requirements.txt
└── README.md
```

【按你实际的项目改，并说明每个目录放什么。】

---

## 六、使用指南（给用户看）

### 6.1 怎么用

【分步骤说明。例如：第 1 步打开界面；第 2 步输入问题；第 3 步查看结果。】

### 6.2 输入输出示例

| 输入 | 输出 | 备注 |
|---|---|---|
| 【】 | 【】 | 【】 |
| 【】 | 【】 | 【】 |

### 6.3 已知限制

【如实写出当前版本的限制。例如：暂不支持多轮追问。有局限不扣分，隐瞒或演示时崩了才扣分。】

---

## 七、二次开发指南

### 7.1 加一个新工具

骨架里已经有两个示例工具（`calculator`、`text_statistics`）。加自己的工具：

1. 在 `tools/__init__.py` 里写函数，第一个参数是 `args: dict`：

```python
def my_tool(args: Dict[str, Any]) -> Dict[str, Any]:
    """一句话说明这个工具做什么、什么时候该调用它。

    参数：xxx（类型），说明
    """
    ...
```

2. 在 `build_default_registry()` 里注册：

```python
registry.register(
    my_tool,
    name="my_tool",
    description="一句话说明这个工具做什么、什么时候该调用它。",
    parameters={
        "type": "object",
        "properties": {"xxx": {"type": "string", "description": "参数说明"}},
        "required": ["xxx"],
    },
)
```

3. 重启应用，模型就能调用它了。

> 工具的 `description` 决定模型**什么时候**调用它，写清楚触发条件比写实现更重要。

### 7.2 换智能体后端

侧边栏可切换：

- `openai_compat`：OpenAI 兼容端点 + 自管 function calling 循环（依赖最少，**推荐先用它跑通**，对应课程第 07-08 讲）
- `ms_agent`：ModelScope-Agent 框架（对应课程第 07 讲 Ch3），需要 `pip install ms-agent` 与 YAML 配置

两条路实现同一个接口，**换后端不用改业务代码**。

### 7.3 关键配置项

| 配置项 | 说明 | 默认值 |
|---|---|---|
| `DASHSCOPE_API_KEY` | 模型 API Key（必填） | 无 |
| `MODEL_NAME` | 模型名 | `qwen-max` |
| `DASHSCOPE_BASE_URL` | OpenAI 兼容端点 | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `TEMPERATURE` | 生成温度 | `0.3` |
| `MAX_TOOL_ROUNDS` | 单次问答最多工具轮数 | `5` |
| `SYSTEM_PROMPT` | 系统提示词 | 见 `agents/core.py` |

---

## 八、测试

```bash
pytest -v
```

【说明测试覆盖了什么。骨架自带的测试只覆盖工具层与配置层；请补充你自己的业务测试。】

---

## 九、AI 协作披露（摘要）

【完整版见 `docs/AI协作披露.md`，这里给摘要 + 链接。必须写，不要只写「本项目使用了 AI 辅助开发」。】

---

## 十、参考与致谢

| 来源 | 用途 | 许可证 / 出处 |
|---|---|---|
| 【】 | 【】 | 【】 |

> 直接复制他人项目必须在此标注并说明改动。

---

**项目成员**：【姓名 1】、【姓名 2】、【姓名 3】
**版本**：【v2.0】 **更新日期**：【】
