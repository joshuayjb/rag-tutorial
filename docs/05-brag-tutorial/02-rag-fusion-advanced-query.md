---
id: 02-rag-fusion-advanced-query
title: 第二章：RAG Fusion 与高级查询策略
sidebar_label: 第2章：RAG Fusion
sidebar_position: 3
---

# 第二章：RAG Fusion 与高级查询策略

> 本章深入 RAG Fusion 技术，结合多查询生成和 RRF 融合排序，大幅提升检索的召回率和精准度。

## 2.1 回顾：单查询的局限

假设我们的知识库有这些文档：
- 文档A："向量嵌入是将文本映射到高维空间的技术..."
- 文档B："Embedding models 将 tokens 转化为浮点数向量..."
- 文档C："语义相似度计算基于余弦距离..."

用户问："文本是怎么变成向量的？"

单次检索可能只匹配到文档A（"文本→向量"），而文档B（"Embedding models"）和文档C（"语义相似度"）可能排名靠后。

**RAG Fusion 解法**：生成多个角度的查询，确保文档A、B、C都被检索到。

---

## 2.2 RAG Fusion 完整实现

### Step 1：多查询生成

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

multi_query_prompt = ChatPromptTemplate.from_template("""
你是一个 AI 搜索优化专家。请为以下问题生成 4 个不同视角的查询变体。

要求：
- 每个变体从不同角度表达同一信息需求
- 使用不同的关键词和表达方式
- 每行一个，不加序号和解释

原始问题：{question}

4 个查询变体：""")

generate_queries_chain = multi_query_prompt | llm | StrOutputParser() | (
    lambda x: [q.strip() for q in x.strip().split("\n") if q.strip()]
)

# 测试
queries = generate_queries_chain.invoke({"question": "文本是怎么变成向量的？"})
for q in queries:
    print(f"  → {q}")
# → 文本向量化原理 嵌入模型工作机制
# → how does text embedding work
# → 自然语言处理 词向量 word2vec BERT
# → 语义表示 sentence transformers 文本特征提取
```

### Step 2：并行检索

```python
from langchain_core.runnables import RunnablePassthrough

def parallel_retrieve(queries: list, retriever, k: int = 5) -> list[list]:
    """对多个查询并行检索"""
    results = []
    for query in queries:
        docs = retriever.invoke(query)[:k]
        results.append(docs)
    return results
```

### Step 3：RRF 融合排序

```python
def reciprocal_rank_fusion(
    results_list: list[list], 
    k: int = 60,
    top_n: int = 5
) -> list:
    """
    倒数排名融合（Reciprocal Rank Fusion）
    
    论文：Cormack, Clarke & Buettcher (2009)
    k=60 是原论文的推荐值，实践中一般不需要调整
    """
    doc_scores = {}
    doc_objects = {}
    
    for result_list in results_list:
        for rank, doc in enumerate(result_list):
            doc_id = doc.page_content  # 用内容作唯一标识
            rrf_score = 1.0 / (rank + k)
            
            if doc_id in doc_scores:
                doc_scores[doc_id] += rrf_score
            else:
                doc_scores[doc_id] = rrf_score
                doc_objects[doc_id] = doc
    
    # 按 RRF 分数排序
    sorted_doc_ids = sorted(doc_scores, key=doc_scores.get, reverse=True)
    
    print(f"\nRRF 融合统计：")
    print(f"  输入文档总数：{sum(len(r) for r in results_list)}")
    print(f"  去重后唯一文档：{len(doc_scores)}")
    print(f"  返回 Top-{top_n}")
    
    return [doc_objects[doc_id] for doc_id in sorted_doc_ids[:top_n]]
```

### Step 4：组合为完整链

```python
from langchain_core.runnables import RunnableLambda

# RAG Fusion 完整链
rag_fusion_chain = (
    # 1. 生成多个查询
    {"queries": generate_queries_chain, "question": RunnablePassthrough()}
    # 2. 并行检索
    | RunnableLambda(lambda x: {
        "results": parallel_retrieve(x["queries"], retriever),
        "question": x["question"]
    })
    # 3. RRF 融合
    | RunnableLambda(lambda x: {
        "context": reciprocal_rank_fusion(x["results"]),
        "question": x["question"]
    })
    # 4. 生成答案
    | {
        "answer": rag_prompt | llm | StrOutputParser(),
        "question": lambda x: x["question"]
    }
)

result = rag_fusion_chain.invoke("向量嵌入的工作原理是什么？")
```

---

## 2.3 HyDE 实战

### 标准 HyDE

```python
hyde_prompt = ChatPromptTemplate.from_template("""
请根据以下问题，生成一段高质量的参考文档片段。
要求：像正式技术文档的一段内容，包含相关专业术语。

问题：{question}

文档片段（150字左右）：""")

def hyde_retrieve(question: str, retriever, k: int = 5):
    """HyDE 检索"""
    # 生成假设文档
    hypothetical = (hyde_prompt | llm | StrOutputParser()).invoke(
        {"question": question}
    )
    print(f"假设文档（前100字）：{hypothetical[:100]}...")
    
    # 用假设文档检索（注意：直接传文本，不是向量）
    return retriever.invoke(hypothetical)[:k]
```

### HyDE vs 普通检索对比

```python
def compare_hyde_vs_normal(question: str, retriever):
    """对比 HyDE 和普通检索的效果"""
    
    print(f"问题：{question}")
    print("-" * 50)
    
    # 普通检索
    normal_docs = retriever.invoke(question)[:3]
    print("\n[普通向量检索 Top-3]")
    for i, doc in enumerate(normal_docs):
        print(f"  [{i+1}] {doc.page_content[:100]}...")
    
    # HyDE 检索
    hyde_docs = hyde_retrieve(question, retriever)[:3]
    print("\n[HyDE 检索 Top-3]")
    for i, doc in enumerate(hyde_docs):
        print(f"  [{i+1}] {doc.page_content[:100]}...")

compare_hyde_vs_normal("余弦相似度和欧氏距离在向量检索中有什么区别？", retriever)
```

---

## 2.4 综合：RAG Fusion + HyDE

将两者结合，效果更佳：

```python
def rag_fusion_with_hyde(question: str, retriever, n_queries: int = 3, k: int = 5):
    """RAG Fusion + HyDE 综合策略"""
    
    # 生成多个查询（包含一个 HyDE 变体）
    queries = generate_queries_chain.invoke({"question": question})[:n_queries]
    
    # 最后加入 HyDE 假设文档查询
    hypothetical = (hyde_prompt | llm | StrOutputParser()).invoke({"question": question})
    queries.append(hypothetical)
    
    # 并行检索
    all_results = parallel_retrieve(queries, retriever, k=k)
    
    # RRF 融合
    return reciprocal_rank_fusion(all_results, top_n=k)

# 测试
docs = rag_fusion_with_hyde("如何在生产环境中优化 RAG 系统的延迟？", retriever)
```

---

## 2.5 效果评估

### 召回率评估

```python
def evaluate_recall(question: str, ground_truth_doc_ids: list, retriever):
    """评估不同检索策略的召回率"""
    
    strategies = {
        "普通检索": lambda q: retriever.invoke(q)[:5],
        "多查询": lambda q: parallel_retrieve(generate_queries_chain.invoke({"question": q}), retriever),
        "RAG Fusion": lambda q: [reciprocal_rank_fusion(parallel_retrieve(generate_queries_chain.invoke({"question": q}), retriever))],
        "HyDE": lambda q: hyde_retrieve(q, retriever),
    }
    
    print(f"\n问题：{question}")
    print(f"目标文档：{ground_truth_doc_ids}")
    
    for name, strategy in strategies.items():
        docs = strategy(question)
        retrieved_ids = [doc.metadata.get("id") for doc in docs if doc.metadata.get("id")]
        hits = len(set(retrieved_ids) & set(ground_truth_doc_ids))
        recall = hits / len(ground_truth_doc_ids) if ground_truth_doc_ids else 0
        print(f"  {name}: Recall@5 = {recall:.2f}")
```

---

## 本章小结

本章介绍了提升检索召回率的核心技术：

1. **多查询生成**：从不同角度覆盖信息需求
2. **RRF 融合**：公平、有效地合并多路检索结果
3. **HyDE**：弥合问题和文档的语义鸿沟
4. **组合使用**：RAG Fusion + HyDE 效果显著

---

## 下一章

[第三章：路由与查询构建](./03-routing-query-construction)
