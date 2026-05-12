---
id: 05-agent-capabilities
title: RAG + Agent 能力扩展
sidebar_label: Agent 能力扩展
sidebar_position: 6
---

# RAG + Agent 能力扩展

> 将 LLM Agent 能力与 RAG 结合，构建能够主动推理、动态检索的智能系统。

## 从 RAG 到 Agentic RAG 的跨越

```
传统 RAG：                    Agentic RAG：
  查询 → 检索 → 生成            查询 → [推理] → 检索/工具 → [推理] → ... → 生成
  （被动、单次）                 （主动、多轮、自适应）
```

---

## 核心 Agent 模式

### ReAct Agent（推荐入门）

```python
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.tools import tool
from langchain import hub

# 定义工具
@tool
def search_knowledge_base(query: str) -> str:
    """搜索内部知识库，查找 RAG 技术相关文档。
    适合：技术原理、实现方法、配置参数等问题。"""
    docs = retriever.invoke(query)
    if not docs:
        return "知识库中未找到相关信息。"
    return "\n\n".join([f"[{i+1}] {d.page_content}" for i, d in enumerate(docs[:3])])

@tool
def search_web(query: str) -> str:
    """搜索最新网络信息。
    适合：最新发布、时事、知识库中没有的内容。"""
    return web_search_tool.invoke(query)

@tool
def calculate(expression: str) -> str:
    """执行数学计算。
    适合：数值计算、统计分析。"""
    try:
        return str(eval(expression))
    except Exception as e:
        return f"计算错误: {e}"

# 创建 Agent
tools = [search_knowledge_base, search_web, calculate]
prompt = hub.pull("hwchase17/react")

agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=6,
    handle_parsing_errors=True,
)

# 执行
result = agent_executor.invoke({
    "input": "Milvus 2.4 相比 2.3 有哪些重要新特性？请结合最新信息回答。"
})
```

### 工具调用 Agent（OpenAI Function Calling）

```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import json

# 定义工具 Schema
tools_schema = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "搜索内部 RAG 技术知识库",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索查询"},
                    "top_k": {"type": "integer", "description": "返回数量", "default": 5}
                },
                "required": ["query"]
            }
        }
    }
]

llm_with_tools = ChatOpenAI(model="gpt-4o-mini").bind_tools(tools_schema)

def run_tool_agent(question: str, max_rounds: int = 5) -> str:
    messages = [HumanMessage(content=question)]
    
    for _ in range(max_rounds):
        response = llm_with_tools.invoke(messages)
        messages.append(response)
        
        if not response.tool_calls:
            break  # 无工具调用，生成完毕
        
        # 执行工具
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            
            if tool_name == "search_knowledge_base":
                result = search_knowledge_base(tool_args["query"])
            else:
                result = f"未知工具: {tool_name}"
            
            messages.append(ToolMessage(
                content=result,
                tool_call_id=tool_call["id"]
            ))
    
    return messages[-1].content
```

---

## 多 Agent 协作

### 专家 Agent 分工

```python
from langgraph.graph import StateGraph, END, START
from typing import TypedDict, Annotated
import operator

class MultiAgentState(TypedDict):
    question: str
    retrieved_docs: list
    analysis: str
    final_answer: str
    messages: Annotated[list, operator.add]

# 检索专家
def retrieval_agent(state: MultiAgentState):
    """专注于检索最相关的文档"""
    docs = retriever.invoke(state["question"])
    return {"retrieved_docs": docs}

# 分析专家  
def analysis_agent(state: MultiAgentState):
    """深度分析检索内容，提炼关键信息"""
    context = "\n\n".join([d.page_content for d in state["retrieved_docs"]])
    analysis = llm.invoke(
        f"请深度分析以下文档，提炼与问题'{state['question']}'最相关的核心要点：\n\n{context}"
    ).content
    return {"analysis": analysis}

# 回答专家
def answer_agent(state: MultiAgentState):
    """基于分析结果生成最终回答"""
    answer = llm.invoke(
        f"问题：{state['question']}\n\n分析结果：{state['analysis']}\n\n请生成清晰、准确的最终回答："
    ).content
    return {"final_answer": answer}

# 质检专家
def qa_agent(state: MultiAgentState):
    """检验答案质量，必要时触发重试"""
    check = llm.invoke(
        f"问题：{state['question']}\n答案：{state['final_answer']}\n\n"
        f"答案是否充分回答了问题？(yes/no/partial)"
    ).content.lower()
    return {"qa_result": check}

# 构建多 Agent 图
workflow = StateGraph(MultiAgentState)
workflow.add_node("retrieval", retrieval_agent)
workflow.add_node("analysis", analysis_agent)
workflow.add_node("answer", answer_agent)
workflow.add_node("qa_check", qa_agent)

workflow.add_edge(START, "retrieval")
workflow.add_edge("retrieval", "analysis")
workflow.add_edge("analysis", "answer")
workflow.add_edge("answer", "qa_check")
workflow.add_conditional_edges(
    "qa_check",
    lambda s: "retrieval" if "no" in s.get("qa_result", "") else END,
    {"retrieval": "retrieval", END: END}
)

app = workflow.compile()
```

---

## 记忆与上下文管理

### 多轮对话 RAG

```python
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# 带对话历史的 RAG 链
contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", "基于对话历史，将最新问题改写为独立的检索查询（不依赖历史上下文）。"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# 历史感知检索器
history_aware_retriever = create_history_aware_retriever(
    llm, retriever, contextualize_q_prompt
)

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", "你是 RAG 技术助手。基于以下上下文回答问题：\n\n{context}"),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# 完整对话 RAG 链
rag_chain = create_retrieval_chain(
    history_aware_retriever,
    create_stuff_documents_chain(llm, qa_prompt)
)

# 管理对话历史
store = {}
def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

conversational_rag = RunnableWithMessageHistory(
    rag_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="chat_history",
    output_messages_key="answer",
)

# 多轮对话
session_id = "user_001"
r1 = conversational_rag.invoke(
    {"input": "什么是向量嵌入？"},
    config={"configurable": {"session_id": session_id}}
)
r2 = conversational_rag.invoke(
    {"input": "它在 RAG 中怎么使用？"},  # 隐含指"向量嵌入"
    config={"configurable": {"session_id": session_id}}
)
```

---

## 生产部署建议

### Agent 安全性

```python
# 1. 工具权限控制
ALLOWED_TOOLS = {
    "basic_user": ["search_knowledge_base"],
    "advanced_user": ["search_knowledge_base", "search_web"],
    "admin": ["search_knowledge_base", "search_web", "write_file"],
}

def get_tools_for_user(user_role: str) -> list:
    allowed = ALLOWED_TOOLS.get(user_role, [])
    return [t for t in ALL_TOOLS if t.name in allowed]

# 2. 最大迭代次数限制
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    max_iterations=8,           # 防止无限循环
    max_execution_time=30,      # 最长执行 30 秒
    early_stopping_method="generate",  # 超限后强制生成答案
)

# 3. 输出内容过滤
def safe_answer(answer: str) -> str:
    """过滤敏感内容"""
    # 根据业务需要实现
    return answer
```

---

## 延伸阅读

- [什么是 Agentic RAG？](../02-advanced-rag-intro/what-is-agentic-rag)
- [Corrective RAG](../03-advanced-rag-deep-dive/corrective-rag)
- [Elysia Agentic RAG 实践](../04-advanced-rag-practice/elysia-agentic-rag)
