---
id: what-is-agentic-rag
title: 什么是 Agentic RAG？
sidebar_label: 什么是 Agentic RAG？
sidebar_position: 5
---

# 什么是 Agentic RAG？

> Agentic RAG 是 RAG 技术演进的最新阶段，将 LLM Agent 的主动推理、工具调用与动态检索能力融合，实现真正智能的知识问答系统。

## 从 RAG 到 Agentic RAG

### 传统 RAG 的局限

传统 RAG 采用固定的"检索 → 生成"流程：

```
用户提问 → [固定检索逻辑] → [一次性生成] → 输出
```

这种方式对于简单问题效果不错，但面对复杂场景时暴露出明显局限：

- **单次检索不足**：复杂问题需要多步推理，一次检索无法覆盖所有信息
- **无法动态调整**：检索策略固定，不能根据中间结果调整
- **缺乏工具调用**：无法使用计算器、代码执行、外部 API 等工具
- **无自我验证**：不能评估自己生成的答案是否合理

### Agentic RAG 的突破

Agentic RAG 赋予系统主动性：

```
用户提问
    ↓
[Agent 决策] ← 推理当前状态，决定下一步
    ↓
[工具调用] → 检索/搜索/计算/代码执行...
    ↓
[观察结果] → 将工具返回结果纳入推理
    ↓
[循环推理] → 直到获得足够信息
    ↓
[最终生成] → 综合所有信息输出答案
```

---

## 核心能力

### 1. 动态检索决策

Agent 可以自主判断：
- **是否需要检索**？（对于常识性问题可能不需要）
- **检索什么**？（根据推理过程动态生成检索查询）
- **何时停止检索**？（信息足够时停止，避免过度检索）

```python
# ReAct 模式示例
thought = "我需要了解用户说的这个公司的最新财报"
action = "search"
action_input = "XXX公司 2024年 财报 营收"
observation = retriever.invoke(action_input)

thought = "财报显示营收增长，我还需要知道竞争对手情况"
action = "search"  
action_input = "XXX公司 主要竞争对手 市场份额"
# ...
```

### 2. 多步推理检索（Multi-hop）

对于需要多步推理的问题：

**示例问题**："参与过《盗梦空间》的导演还执导了哪些获得奥斯卡最佳影片的电影？"

```
Step 1: 检索「盗梦空间导演是谁」→ Christopher Nolan
Step 2: 检索「Christopher Nolan 执导的电影列表」→ [列表]
Step 3: 检索「这些电影中哪些获得奥斯卡最佳影片」→ 答案
```

### 3. 工具调用生态

Agentic RAG 可以调用各种工具：

| 工具类型 | 示例 | 用途 |
|---------|------|------|
| 向量检索 | VectorStore | 语义搜索内部知识库 |
| 网络搜索 | Tavily、Serper | 获取实时信息 |
| 代码执行 | Python REPL | 数学计算、数据分析 |
| 数据库查询 | SQL | 结构化数据检索 |
| 外部 API | 天气、股票 | 实时数据获取 |
| 文件操作 | 读写文件 | 处理上传文档 |

### 4. 自我反思与修正

**Self-RAG** 模式：

```
生成答案
    ↓
[自我评估] 检查：
  - 答案是否忠实于检索内容？（Faithfulness Check）
  - 答案是否完整回答了问题？（Completeness Check）
  - 是否有明显错误或矛盾？（Consistency Check）
    ↓
如果不满足 → 重新检索/重新生成
如果满足   → 输出最终答案
```

---

## 主要架构模式

### 模式一：ReAct（Reasoning + Acting）

交替进行推理（Thought）和行动（Action）：

```
Thought: 我需要查找 X 的相关信息
Action: search("X 的定义和应用场景")
Observation: [检索结果]

Thought: 检索结果提到了 Y，我需要进一步了解 Y
Action: search("Y 与 X 的关系")
Observation: [检索结果]

Thought: 现在我有足够信息了
Action: finish("综合答案...")
```

### 模式二：Plan-and-Execute

先规划，再执行：

```
[规划阶段] 将问题分解为执行计划：
  1. 查找 A 的背景信息
  2. 查找 B 的最新数据
  3. 对比 A 和 B

[执行阶段] 按计划逐步检索执行

[汇总阶段] 综合所有子任务结果生成答案
```

### 模式三：多 Agent 协作

不同 Agent 各司其职：

```
┌─────────────┐
│ 主控 Agent  │ ← 任务分发与协调
└──────┬──────┘
       │
   ┌───┴───┐
   ▼       ▼
检索 Agent  推理 Agent
（负责知识   （负责逻辑
  检索）       推理）
       │       │
       └───┬───┘
           ▼
      验证 Agent
    （检查答案质量）
           │
           ▼
        最终输出
```

### 模式四：Corrective RAG（CRAG）

对检索结果质量自动修正：

```
检索 → 相关性评分器打分
  ├── 分数高（>0.7）→ 直接使用
  ├── 分数低（<0.3）→ 丢弃，改用网络搜索
  └── 分数中等      → 提炼关键信息 + 网络搜索补充
```

---

## 实现框架

### LangGraph

最适合构建复杂 Agentic RAG 工作流：

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, List

class AgentState(TypedDict):
    question: str
    documents: List[str]
    generation: str
    web_search: bool

# 定义节点
def retrieve(state):
    docs = retriever.invoke(state["question"])
    return {"documents": docs}

def grade_documents(state):
    # 评估文档相关性
    filtered = [d for d in state["documents"] if is_relevant(d, state["question"])]
    web_search = len(filtered) < 2  # 相关文档不足时触发网络搜索
    return {"documents": filtered, "web_search": web_search}

def web_search(state):
    results = web_search_tool.invoke(state["question"])
    return {"documents": state["documents"] + [results]}

def generate(state):
    answer = llm.invoke(format_prompt(state["question"], state["documents"]))
    return {"generation": answer}

# 构建图
workflow = StateGraph(AgentState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("web_search", web_search)
workflow.add_node("generate", generate)

# 条件边
workflow.add_conditional_edges(
    "grade_documents",
    lambda s: "web_search" if s["web_search"] else "generate"
)
```

### LlamaIndex Agent

```python
from llama_index.core.agent import ReActAgent
from llama_index.core.tools import QueryEngineTool

# 将向量检索器封装为工具
query_tool = QueryEngineTool.from_defaults(
    query_engine=vector_index.as_query_engine(),
    name="knowledge_base_search",
    description="搜索公司内部知识库，适合查询产品、流程、政策等信息"
)

# 创建 ReAct Agent
agent = ReActAgent.from_tools(
    [query_tool, web_search_tool, calculator_tool],
    llm=llm,
    verbose=True,
    max_iterations=10
)

response = agent.chat("分析我们公司Q3销售额与竞争对手的差距")
```

---

## 与传统 RAG 对比

| 维度 | 传统 RAG | Agentic RAG |
|------|---------|------------|
| 检索次数 | 固定（通常1次） | 动态（1到N次） |
| 检索决策 | 规则固定 | 模型自主决定 |
| 工具使用 | 仅向量检索 | 多种工具可调用 |
| 处理复杂问题 | 有限 | 强（多步推理） |
| 延迟 | 低 | 较高（多轮交互） |
| 成本 | 低 | 较高 |
| 可控性 | 高 | 需要设计约束 |

---

## 适用场景与选型建议

**选择传统 RAG 当：**
- 问题简单直接，一次检索足够
- 延迟敏感，需要快速响应
- 预算有限，需要控制 LLM 调用次数

**选择 Agentic RAG 当：**
- 问题复杂，需要多步推理
- 需要访问多种信息源
- 需要调用外部工具（计算、代码执行等）
- 需要自我验证与修正能力

---

## 2025 年 Agentic RAG 最新进展

### 主流框架生态演进

| 框架 | 2025 主要更新 |
|------|-------------|
| LangGraph | 支持人在回路（Human-in-the-Loop）、持久化状态、子图嵌套 |
| LlamaIndex Workflows | 事件驱动架构替代 ReAct，更灵活的多步工作流 |
| AutoGen v0.4 | 异步消息驱动，支持分布式多 Agent 部署 |
| CrewAI | 生产级多 Agent 编排，内置角色分工与任务委派 |
| MCP（Model Context Protocol） | Anthropic 提出的标准化工具/数据源接入协议，成为 Agentic RAG 工具集成新标准 |

### 新架构模式：Plan-and-Execute RAG

```
用户查询
   ↓
[规划器 Planner]
  ├── 分析问题复杂度
  ├── 生成子任务列表
  └── 分配给专业执行器
        ↓
[并行执行器 Executor]
  ├── 检索 Agent（向量/图谱）
  ├── 计算 Agent（代码执行）
  └── 验证 Agent（事实核查）
        ↓
[合并器 Aggregator]
  └── 整合结果，生成最终答案
```

**优势**：大幅减少串行等待，复杂问题处理速度提升 3-5x

### Agentic RAG 与记忆系统集成

2025 年，记忆系统（Memory）成为 Agentic RAG 的标配组件：

```
┌─────────────────────────────────────────┐
│           Agentic RAG + Memory          │
├──────────────┬──────────────────────────┤
│ 工作记忆      │ 当前对话上下文、推理轨迹    │
│ (Working)    │ → 存储在上下文窗口          │
├──────────────┼──────────────────────────┤
│ 情景记忆      │ 历史对话摘要、用户偏好      │
│ (Episodic)   │ → 向量数据库检索            │
├──────────────┼──────────────────────────┤
│ 语义记忆      │ 领域知识库、事实文档        │
│ (Semantic)   │ → RAG 检索                 │
├──────────────┼──────────────────────────┤
│ 程序记忆      │ 工具使用经验、技能脚本      │
│ (Procedural) │ → 工具调用缓存              │
└──────────────┴──────────────────────────┘
```

### 生产环境最佳实践（2025）

**可观测性（Observability）**
- 使用 LangSmith、Phoenix（Arize）等工具追踪 Agent 推理链
- 记录每次检索决策及依据，便于调试和优化

**安全性（Safety）**
- 为 Agent 设置工具调用权限白名单
- 关键操作（如写数据库）设置人在回路确认
- 检索内容注入防护（防止 Prompt Injection）

**成本控制**
- 设置最大迭代次数上限（通常 5-10 次）
- 对常见查询模式做缓存，避免重复检索
- 使用小模型做初步路由决策，大模型负责复杂推理

---

## 小结

Agentic RAG 代表了 RAG 技术的最新演进方向，通过赋予系统主动推理和工具调用能力，大幅提升了处理复杂问题的能力。随着 LLM 推理能力的增强和多 Agent 框架的成熟，Agentic RAG 正在成为企业级智能问答系统的主流选择。2025 年，随着 MCP 协议标准化与记忆系统的融合，Agentic RAG 已从实验性技术走向生产级基础设施。

---

## 延伸阅读

- [从零到一 RAG 实战](../05-brag-tutorial/index)
- [Elysia Agentic RAG 实践案例](../04-advanced-rag-practice/elysia-agentic-rag)
- [Corrective RAG 深入解析](../03-advanced-rag-deep-dive/corrective-rag)
- [Self-RAG 详解](../03-advanced-rag-deep-dive/self-rag)
