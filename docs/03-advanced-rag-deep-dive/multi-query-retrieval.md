---
id: multi-query-retrieval
title: 多查询检索策略
sidebar_label: 多查询检索策略
sidebar_position: 3
---

# 多查询检索策略

> 单一查询往往只能检索到问题的部分相关文档，多查询策略通过生成多个语义变体来全面覆盖相关信息。

## 为什么需要多查询？

### 向量检索的方向性局限

向量检索基于语义相似度，但同一个信息需求可以用完全不同的方式表达：

```
用户问题："RAG 和微调哪个更好？"

可能相关的文档表述：
✓ "RAG 与 Fine-tuning 的对比分析"
✓ "什么时候用微调，什么时候用检索增强？"
✓ "LLM 知识注入的两种主要方式比较"
✓ "检索增强生成的优缺点"

单次查询可能只匹配到其中1-2篇，多查询可以覆盖全部。
```

---

## 多查询生成

### 基本实现

```python
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
    llm=llm
)

# 自动生成多个查询变体并合并结果
docs = multi_query_retriever.invoke("RAG 和微调哪个更好？")
```

### 自定义查询生成提示词

```python
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import BaseOutputParser

class LineListOutputParser(BaseOutputParser[list[str]]):
    def parse(self, text: str) -> list[str]:
        lines = text.strip().split("\n")
        return [l.strip() for l in lines if l.strip()]

QUERY_PROMPT = PromptTemplate(
    input_variables=["question"],
    template="""你是一个 AI 助手，帮助用户从向量数据库中检索相关文档。
    
请为以下用户问题生成 4 个不同视角的查询变体，以提高检索的覆盖率。
每行一个查询，不要编号，不要解释。

用户问题：{question}

4个查询变体："""
)

llm_chain = QUERY_PROMPT | llm | LineListOutputParser()
multi_query_retriever = MultiQueryRetriever(
    retriever=base_retriever,
    llm_chain=llm_chain,
    parser_key="lines"
)
```

---

## RAG Fusion

RAG Fusion 是多查询检索的进阶版，加入了 RRF（倒数排名融合）对多路结果重新排序。

### 完整流程

```
原始查询
    ↓
[LLM 生成 4 个查询变体]
    ↓
对每个查询分别检索（共 5 路 × Top-5 = 25 个文档）
    ↓
[RRF 融合排序]
    ↓
取 Top-5 最终结果
    ↓
生成答案
```

### 手动实现 RAG Fusion

```python
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

def reciprocal_rank_fusion(results: list[list], k: int = 60) -> list:
    """对多路检索结果进行 RRF 融合"""
    fused_scores = {}
    
    for docs in results:
        for rank, doc in enumerate(docs):
            doc_key = doc.page_content  # 使用内容作为唯一标识
            if doc_key not in fused_scores:
                fused_scores[doc_key] = {"doc": doc, "score": 0}
            fused_scores[doc_key]["score"] += 1 / (rank + k)
    
    # 按融合分数排序
    reranked = sorted(
        fused_scores.values(),
        key=lambda x: x["score"],
        reverse=True
    )
    return [item["doc"] for item in reranked]


# 构建 RAG Fusion 链
generate_queries = (
    QUERY_PROMPT
    | llm
    | StrOutputParser()
    | (lambda x: x.split("\n"))
)

retrieval_chain = generate_queries | retriever.map() | reciprocal_rank_fusion

final_chain = (
    {"context": retrieval_chain, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | StrOutputParser()
)

answer = final_chain.invoke("RAG 和微调哪个更好？")
```

---

## 查询分解（Query Decomposition）

对于复杂问题，先分解为多个子问题，分别检索后汇总。

### 顺序分解（Step-back）

```
复杂问题："2024 年 AI 领域发展最快的方向对哪些行业影响最大？"

分解为：
  子问题1：2024 年 AI 领域有哪些主要发展方向？
  子问题2：每个发展方向影响了哪些行业？
  子问题3：影响程度如何衡量？

分别检索每个子问题 → 汇总生成综合答案
```

### 并行分解（Least-to-Most）

```python
decompose_prompt = """将以下复杂问题分解为 3-5 个更简单的子问题。
每个子问题应该可以独立回答，所有子问题的答案组合起来可以回答原问题。

复杂问题：{question}

子问题列表（每行一个）："""

# 并行检索所有子问题
sub_questions = decompose(original_question)
sub_answers = [rag_chain.invoke(q) for q in sub_questions]

# 汇总生成最终答案
final_answer = synthesize(original_question, sub_answers)
```

---

## Step-Back Prompting

先将具体问题抽象到更高层次，再检索原则性知识。

```
具体问题："LangChain 的 RetrievalQA 和 ConversationalRetrievalChain 有什么区别？"

Step-back 抽象问题："检索增强生成系统中，有状态对话与无状态 QA 的主要设计差异是什么？"

先检索高层次问题（获得通用原则）→ 再检索具体问题 → 综合作答
```

```python
step_back_prompt = """你是一个专家。给定一个具体问题，请生成一个更高层次、
更通用的"退一步"版本的问题，以获得更宏观的背景知识。

具体问题：{question}
高层次问题："""

step_back_chain = step_back_prompt | llm | StrOutputParser()
```

---

## 方法对比

| 方法 | 原理 | 优势 | 劣势 | 适用场景 |
|------|------|------|------|---------|
| 多查询（Multi-Query） | 生成多个语义变体 | 提高召回率 | LLM 调用增加 | 通用场景 |
| RAG Fusion | 多查询 + RRF | 更精准的结果排序 | 成本较高 | 高质量需求 |
| 查询分解 | 拆分子问题 | 处理复杂问题 | 延迟高 | 多跳推理 |
| Step-Back | 先抽象再具体 | 背景知识更丰富 | 有时偏离原问题 | 专业领域 |

---

## 最佳实践

1. **简单问题不需要多查询**：增加 LLM 调用次数必然增加延迟和成本
2. **生成数量**：3-5 个变体通常足够，过多会引入噪音
3. **温度设置**：生成查询变体时，稍高的温度（0.3-0.5）可增加多样性
4. **去重**：对多路检索结果务必去重，避免重复内容输入 LLM

---

## 延伸阅读

- [HyDE 假设文档嵌入](./hyde-hypothetical-document)
- [重排序策略](./reranking-strategies)
- [第二章：RAG Fusion 与高级查询（实战）](../05-brag-tutorial/02-rag-fusion-advanced-query)
