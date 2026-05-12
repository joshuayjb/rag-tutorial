---
id: advanced-rag-interpretation
title: Advanced RAG 深度解读
sidebar_label: Advanced RAG 深度解读
sidebar_position: 6
---

# Advanced RAG 深度解读

> 本文深入剖析 Advanced RAG 的核心技术原理，帮助你真正理解每种优化手段背后的逻辑，而不仅仅是"知道有这种方法"。

## 为什么需要 Advanced RAG？

让我们用数据说话。一项针对 Naive RAG 系统的研究表明：

- **40-60%** 的情况下，最相关文档未能排在前3位
- **30%** 的情况下，模型生成了检索文档中没有的信息（幻觉）
- **固定分块**导致约 **25%** 的语义完整性损失

Advanced RAG 正是针对这三大痛点的系统性优化方案。

---

## 核心优化一：查询理解与改写

### 问题根源

用户的自然语言查询与文档库的语言风格往往存在 **语义鸿沟**：

```
用户问：「苹果手机怎么截图？」
文档写：「iPhone 屏幕截图操作指南 - 同时按下侧边键与音量调高键」
```

词汇不同，但语义相同。Naive RAG 的向量检索可以在一定程度上弥合这一差距，但效果有限。

### 解决方案

#### 方案1：查询重写（Query Rewriting）

```python
rewrite_prompt = """
请将以下用户问题改写为更适合文档检索的形式。
改写应该：更规范、包含关键术语、去除口语化表达。

用户问题：{query}
改写后的检索查询：
"""
```

#### 方案2：多查询生成（Multi-Query）

从不同角度生成多个查询变体，取并集扩大召回：

```python
multi_query_prompt = """
请为以下问题生成5个语义相近但表达不同的查询版本，
以覆盖更广泛的相关文档。

原始问题：{question}

5个查询版本：
1.
2.
3.
4.
5.
"""
```

**效果原理**：不同表述的查询在向量空间中占据不同位置，共同检索可显著提高召回率。

#### 方案3：HyDE（Hypothetical Document Embeddings）

**核心洞察**：答案文档的向量 与 问题的向量 不在同一语义空间，但 假设答案的向量 与 真实答案文档的向量 高度接近。

```python
hyde_prompt = """
请根据以下问题，生成一段可能出现在专业文档中的回答片段。
注意：这是假设性内容，用于改善检索效果，不需要完全准确。

问题：{question}
假设性回答（100-200字）：
"""

# 用假设答案的向量检索，而非用问题向量
hypothetical_doc = llm.invoke(hyde_prompt.format(question=query))
results = vectorstore.similarity_search(hypothetical_doc, k=5)
```

---

## 核心优化二：索引与检索策略

### 父子文档检索（Parent Document Retriever）

**问题**：大块文档包含丰富上下文但检索精度低；小块文档检索精准但上下文不足。

**解决**：两套索引，分工协作：

```
建立双层索引：
  父文档（512-2048 tokens）→ 提供完整上下文给 LLM
    ├── 子块1（128 tokens）→ 向量化，用于检索
    ├── 子块2（128 tokens）→ 向量化，用于检索
    └── 子块3（128 tokens）→ 向量化，用于检索

检索逻辑：
  查询 → 匹配最相关的子块 → 返回对应的父文档
```

```python
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore

# 父文档切分器（较大）
parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)
# 子文档切分器（较小，用于检索）
child_splitter = RecursiveCharacterTextSplitter(chunk_size=400)

store = InMemoryStore()
retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)
```

### 混合检索深度解析

**BM25 原理**（稀疏检索）：

```
BM25(Q, D) = Σ IDF(qi) × [f(qi,D) × (k1+1)] / [f(qi,D) + k1 × (1 - b + b × |D|/avgdl)]
```

- 对精确关键词匹配效果极好
- 对 **专有名词、产品型号、人名** 等效果尤为突出

**向量检索**（稠密检索）：

- 基于语义相似度，理解同义词和近义词
- 对 **概念性查询、模糊描述** 效果更好

**最佳融合策略 - RRF**：

```python
def rrf_fusion(results_dense, results_sparse, k=60):
    """倒数排名融合"""
    scores = {}
    
    for rank, (doc_id, doc) in enumerate(results_dense):
        scores[doc_id] = scores.get(doc_id, 0) + 1 / (rank + k)
    
    for rank, (doc_id, doc) in enumerate(results_sparse):
        scores[doc_id] = scores.get(doc_id, 0) + 1 / (rank + k)
    
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)
```

---

## 核心优化三：重排序（Reranking）

### 为什么向量检索后还需要重排序？

向量检索（Bi-Encoder）的本质是：预先计算所有文档的向量，查询时只计算查询向量，通过向量距离排序。

这种方式很快，但有精度损失：Bi-Encoder 无法同时关注查询和文档之间的细粒度交互信息。

Cross-Encoder 则不同：它将查询和文档**拼接在一起**，让模型充分学习两者之间的语义关系，精度远高于 Bi-Encoder，但无法预计算。

```
Bi-Encoder（向量检索）：
  query_emb = encode(query)          # 独立编码
  doc_emb = encode(document)         # 独立编码
  score = cosine_similarity(q, d)    # 简单向量计算

Cross-Encoder（重排序）：
  score = model.score(query + [SEP] + document)  # 联合编码，充分交互
```

### 实用重排序配置

```python
# 两阶段检索：粗召回 + 精排
# 阶段1：向量检索召回 Top-50
initial_results = vectorstore.similarity_search(query, k=50)

# 阶段2：Cross-Encoder 从 50 个中精选 Top-5
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")
scores = reranker.predict([(query, doc.page_content) for doc in initial_results])

# 按重排序得分排序，取前5
ranked_results = [doc for _, doc in sorted(
    zip(scores, initial_results), 
    key=lambda x: x[0], 
    reverse=True
)][:5]
```

---

## 核心优化四：上下文压缩

### 问题：噪音文档降低生成质量

即使经过重排序，检索到的文档中仍可能包含大量与问题无关的句子。这些"噪音"会：
- 稀释关键信息，干扰 LLM 注意力
- 消耗宝贵的上下文窗口
- 增加 token 成本

### 解决：LLM-based 上下文压缩

```python
from langchain.retrievers.document_compressors import LLMChainExtractor

# 使用 LLM 从每个文档中提取与查询最相关的句子
compressor = LLMChainExtractor.from_llm(llm)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=retriever
)

# 压缩后：每个文档只返回最相关的1-3句话
compressed_docs = compression_retriever.invoke(query)
```

### 压缩效果示例

**原始检索内容**（500 tokens）：
> "LangChain 是一个开源框架，由 Harrison Chase 于2022年创建...（大量背景介绍）...其中 RAG 模块支持多种向量数据库接入，包括 Chroma、Pinecone、Weaviate 等...（其他功能介绍）...关于 Retriever 接口，它提供了统一的...（接口说明）"

**压缩后**（80 tokens）：
> "LangChain 的 RAG 模块支持多种向量数据库接入，包括 Chroma、Pinecone、Weaviate 等，并提供统一的 Retriever 接口。"

---

## 核心优化五：路由与查询构建

### 语义路由（Semantic Routing）

当系统有多个知识库时，自动判断应该查询哪个：

```python
routes = [
    Route(
        name="product_docs",
        utterances=["产品功能", "如何使用", "操作步骤", "功能说明"],
    ),
    Route(
        name="technical_docs", 
        utterances=["API 接口", "代码示例", "技术规格", "集成方式"],
    ),
    Route(
        name="faq",
        utterances=["常见问题", "故障排查", "错误原因", "解决方法"],
    ),
]
```

### 自查询检索器（Self-Query Retriever）

将自然语言查询中的过滤条件提取出来，转化为结构化过滤：

```
用户查询：「2024年发布的、关于计算机视觉的论文」

自动提取：
  语义查询：「计算机视觉」
  过滤条件：year >= 2024 AND category = "paper"

转化为：
  vectorstore.similarity_search(
      "计算机视觉",
      filter={"year": {"$gte": 2024}, "type": "paper"}
  )
```

---

## 综合架构：Production-Ready RAG

将以上所有优化整合：

```
用户查询
    ↓
语义路由（选择知识库）
    ↓
查询理解（改写 + 扩展 + 意图识别）
    ↓
并行检索：
  ├── 向量检索（Top-50）
  └── BM25 检索（Top-50）
    ↓
RRF 融合（合并排序）
    ↓
Cross-Encoder 重排序（Top-10 → Top-5）
    ↓
上下文压缩（提取关键句）
    ↓
LLM 生成（带引用）
    ↓
Faithfulness 检验 → 不通过则重新生成
    ↓
输出答案
```

---

## 性能优化小结

| 优化手段 | 提升维度 | 效果（相对基线） | 实现难度 |
|---------|---------|--------------|---------|
| 查询改写 | 召回率 | +15~25% | ⭐⭐ |
| 多查询 | 召回率 | +20~35% | ⭐⭐ |
| HyDE | 精确率 | +10~20% | ⭐⭐ |
| 父子文档 | 上下文完整性 | +15~30% | ⭐⭐⭐ |
| 混合检索 | 综合召回率 | +20~40% | ⭐⭐⭐ |
| 重排序 | 精确率@3 | +25~45% | ⭐⭐ |
| 上下文压缩 | 生成质量 | +10~20% | ⭐⭐⭐ |

---

## 延伸阅读

- [向量搜索基础原理](../03-advanced-rag-deep-dive/vector-search-fundamentals)
- [混合检索详解](../03-advanced-rag-deep-dive/hybrid-search)
- [重排序策略深入](../03-advanced-rag-deep-dive/reranking-strategies)
- [从零到一 RAG 实战](../05-brag-tutorial/01-query-understanding-transformation)
