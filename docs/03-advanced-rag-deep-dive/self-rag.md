---
id: self-rag
title: Self-RAG
sidebar_label: Self-RAG
sidebar_position: 12
---

# Self-RAG：自反思检索增强生成

> Self-RAG 训练模型生成特殊的反思标记（Reflection Tokens），让模型自主控制检索时机和质量评估，实现按需检索与自我校验。

## 核心创新

传统 RAG 强制检索（每次都检索），Self-RAG 让模型自己决定：

```
模型生成过程中，按需输出特殊标记：

[Retrieve]   → 是否需要检索？
[ISREL]      → 检索内容是否相关？
[ISSUP]      → 答案是否有文档支撑？
[ISUSE]      → 整体回答是否有用？
```

---

## 四种反思标记

| 标记 | 含义 | 可能值 |
|------|------|--------|
| `[Retrieve]` | 是否触发检索 | `yes` / `no` / `continue` |
| `[ISREL]` | 文档是否相关 | `relevant` / `irrelevant` |
| `[ISSUP]` | 答案是否由文档支撑 | `fully supported` / `partially supported` / `no support` |
| `[ISUSE]` | 回答整体是否有用 | 1-5 分 |

---

## 工作流程

```
输入问题
    ↓
[Retrieve=yes?]
  ├── no  → 直接生成答案（不需要外部知识）
  └── yes → 检索文档
                ↓
          [ISREL 评估每个文档]
                ↓
          只使用 relevant 文档生成
                ↓
          [ISSUP 检查每个生成段落]
                ↓
          [ISUSE 评估整体回答]
                ↓
          选择最高分的回答输出
```

---

## 实现（基于 LangGraph 模拟）

```python
def should_retrieve(state):
    """判断是否需要检索"""
    judge_prompt = """判断回答以下问题是否需要检索外部文档。
    
问题：{question}
    
如果是需要具体事实/数据/最新信息，回答 'yes'。
如果是通用知识/推理/创作，回答 'no'。

回答（yes/no）："""
    
    result = llm.invoke(judge_prompt.format(question=state["question"]))
    return "retrieve" if "yes" in result.content.lower() else "generate_direct"

def assess_relevance(state):
    """评估检索文档的相关性"""
    relevant_docs = []
    for doc in state["documents"]:
        assess_prompt = f"""文档：{doc.page_content}
问题：{state['question']}
这个文档对回答问题有帮助吗？(yes/no)"""
        
        result = llm.invoke(assess_prompt)
        if "yes" in result.content.lower():
            relevant_docs.append(doc)
    
    return {"documents": relevant_docs}

def assess_support(state):
    """评估答案是否有文档支撑"""
    assess_prompt = """答案：{answer}
参考文档：{documents}

答案中的关键信息是否都能在参考文档中找到支撑？
评分：fully_supported / partially_supported / no_support"""
    
    result = llm.invoke(assess_prompt.format(
        answer=state["generation"],
        documents="\n".join([d.page_content for d in state["documents"]])
    ))
    return {"support_score": result.content}
```

---

## Self-RAG vs CRAG

| 维度 | Self-RAG | CRAG |
|------|---------|------|
| 检索控制 | 模型内部决定（训练得到） | 工作流外部控制 |
| 实现方式 | 需要专门训练的模型 | 工作流 + 通用 LLM |
| 灵活性 | 低（依赖预训练） | 高（可任意配置） |
| 效果 | 理论上更优雅 | 实用性更强 |
| 部署成本 | 高（需要特定模型） | 低（使用现有模型） |

---

## 适用建议

**使用 Self-RAG 当：**
- 你能访问专门训练的 Self-RAG 模型
- 对推理效率要求高（减少不必要检索）
- 需要细粒度的答案质量控制

**使用 CRAG/LangGraph 模拟当：**
- 使用通用 LLM（GPT-4、Claude 等）
- 需要快速落地，无法训练专用模型
- 需要灵活定制工作流

---

## 参考资源

- 论文：[Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511)
- 开源模型：[selfrag/selfrag_llama2_7b](https://huggingface.co/selfrag/selfrag_llama2_7b)

---

## 延伸阅读

- [Corrective RAG](./corrective-rag)
- [什么是 Agentic RAG？](../02-advanced-rag-intro/what-is-agentic-rag)
