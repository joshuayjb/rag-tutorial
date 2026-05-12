---
id: corrective-rag
title: Corrective RAG（CRAG）
sidebar_label: Corrective RAG
sidebar_position: 11
---

# Corrective RAG（CRAG）

> CRAG 通过自动评估检索结果质量，在检索不足时触发网络搜索补充，实现自我纠正的智能检索流程。

## 核心思想

传统 RAG 盲目信任检索结果，即使检索到不相关的文档也会传给 LLM 生成。CRAG 引入了**检索质量评估**机制：

```
检索 → 质量评估
  ├── 高质量（相关）  → 直接使用
  ├── 低质量（不相关）→ 丢弃，改用网络搜索
  └── 模糊（部分相关）→ 提炼关键词 + 网络搜索补充
```

---

## 完整流程

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict

class CRAGState(TypedDict):
    question: str
    documents: list
    generation: str
    web_search_needed: bool

# 步骤1：检索
def retrieve(state):
    docs = retriever.invoke(state["question"])
    return {"documents": docs}

# 步骤2：评估检索文档相关性
def grade_documents(state):
    """使用 LLM 评分，过滤不相关文档"""
    grade_prompt = """你是一个文档相关性评估器。
    
文档：{document}
用户问题：{question}

这个文档是否与问题相关？仅回答 'yes' 或 'no'。"""
    
    filtered_docs = []
    web_search_needed = False
    
    for doc in state["documents"]:
        score = llm.invoke(grade_prompt.format(
            document=doc.page_content,
            question=state["question"]
        ))
        if "yes" in score.content.lower():
            filtered_docs.append(doc)
        else:
            web_search_needed = True  # 有文档被过滤，补充网络搜索
    
    return {
        "documents": filtered_docs,
        "web_search_needed": web_search_needed
    }

# 步骤3：网络搜索（可选）
def web_search(state):
    """当本地文档不足时，补充网络搜索"""
    search_results = web_search_tool.invoke(state["question"])
    new_doc = Document(page_content=search_results)
    return {"documents": state["documents"] + [new_doc]}

# 步骤4：生成答案
def generate(state):
    context = "\n\n".join([d.page_content for d in state["documents"]])
    answer = rag_chain.invoke({
        "context": context,
        "question": state["question"]
    })
    return {"generation": answer}

# 构建工作流
workflow = StateGraph(CRAGState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("web_search", web_search)
workflow.add_node("generate", generate)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "grade_documents")
workflow.add_conditional_edges(
    "grade_documents",
    lambda s: "web_search" if s["web_search_needed"] else "generate"
)
workflow.add_edge("web_search", "generate")
workflow.add_edge("generate", END)

app = workflow.compile()
result = app.invoke({"question": "RAG 的最新研究进展"})
```

---

## 查询关键词提炼

在触发网络搜索前，先优化搜索查询：

```python
rewrite_prompt = """
请将以下问题重写为适合网络搜索的关键词形式（去除疑问语气，保留核心词）。

问题：{question}
关键词："""

def web_search_with_rewrite(state):
    # 先重写查询
    refined_query = llm.invoke(
        rewrite_prompt.format(question=state["question"])
    ).content
    
    # 再搜索
    results = web_search_tool.invoke(refined_query)
    return {"documents": state["documents"] + [Document(page_content=results)]}
```

---

## CRAG vs 传统 RAG

| 场景 | 传统 RAG | CRAG |
|------|---------|------|
| 知识库内的问题 | ✅ 正常回答 | ✅ 正常回答 |
| 知识库外的问题 | ❌ 幻觉或"不知道" | ✅ 网络搜索补充 |
| 时效性问题 | ❌ 过时信息 | ✅ 实时搜索 |
| 检索结果不相关 | ❌ 基于噪音生成 | ✅ 自动过滤 |

---

## 延伸阅读

- [什么是 Agentic RAG？](../02-advanced-rag-intro/what-is-agentic-rag)
- [Self-RAG](./self-rag)
- 论文：[Corrective Retrieval Augmented Generation](https://arxiv.org/abs/2401.15884)
