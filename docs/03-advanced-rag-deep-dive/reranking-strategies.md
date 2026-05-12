---
id: reranking-strategies
title: 重排序策略
sidebar_label: 重排序策略
sidebar_position: 5
---

# 重排序策略（Reranking）

> 重排序是 RAG 系统中投入产出比最高的优化手段之一：用较低的计算成本，显著提升最终的检索精度。

## 为什么需要重排序？

向量检索（Bi-Encoder）天然存在精度上限：

```
向量检索过程：
  query_emb = encode(query)           # 查询独立编码
  doc_emb = encode(document)          # 文档独立编码（预计算）
  score = cosine(query_emb, doc_emb)  # 简单点积

问题：查询和文档的语义从未真正"交互"，
      无法捕获细粒度的相关性信号。
```

**Two-stage 架构**解决这一问题：

```
阶段1：向量检索（快，粗）
  从百万文档中快速找出 Top-50 候选

阶段2：重排序（精，慢）
  对 50 个候选进行精排，返回 Top-5
```

---

## Cross-Encoder 重排序

### 原理

Cross-Encoder 将查询和文档拼接后输入 BERT 类模型，充分学习两者间的语义交互：

```
输入：[CLS] 查询文本 [SEP] 文档文本 [SEP]
输出：相关性分数（0-1）
```

与 Bi-Encoder 对比：

| | Bi-Encoder | Cross-Encoder |
|---|---|---|
| 编码方式 | 独立编码 | 联合编码 |
| 文档向量 | 可预计算 | 不可预计算 |
| 单次计算量 | 低 | 高 |
| 精度 | 中 | 高 |
| 适合阶段 | 召回（Recall） | 精排（Rerank） |

### 实现

```python
from sentence_transformers import CrossEncoder

# 加载重排序模型
reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=512)

def rerank(query: str, documents: list, top_n: int = 5) -> list:
    """使用 Cross-Encoder 重排序"""
    # 构建 (query, document) 对
    pairs = [(query, doc.page_content) for doc in documents]
    
    # 计算相关性分数
    scores = reranker.predict(pairs)
    
    # 按分数排序
    ranked = sorted(
        zip(scores, documents),
        key=lambda x: x[0],
        reverse=True
    )
    
    return [doc for _, doc in ranked[:top_n]]

# 在检索后使用
initial_docs = vectorstore.similarity_search(query, k=50)
reranked_docs = rerank(query, initial_docs, top_n=5)
```

### LangChain 集成

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

# 初始化 Cross-Encoder
model = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3")
compressor = CrossEncoderReranker(model=model, top_n=5)

# 构建两阶段检索器
two_stage_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectorstore.as_retriever(search_kwargs={"k": 30})
)

docs = two_stage_retriever.invoke("RAG 系统如何评估检索质量？")
```

---

## 主流重排序模型

### 开源模型

| 模型 | 语言 | 特点 | 推荐指数 |
|------|------|------|---------|
| `bge-reranker-v2-m3` | 中英文 | 多语言，效果优秀 | ⭐⭐⭐⭐⭐ |
| `bge-reranker-large` | 中英文 | 中文最佳之一 | ⭐⭐⭐⭐ |
| `ms-marco-MiniLM-L-6-v2` | 英文 | 轻量快速 | ⭐⭐⭐ |
| `jina-reranker-v2-base` | 多语言 | 支持长文本 | ⭐⭐⭐⭐ |

### 商业 API

**Cohere Reranker**

```python
import cohere

co = cohere.Client("your-api-key")

results = co.rerank(
    query="RAG 的核心优势是什么？",
    documents=[doc.page_content for doc in initial_docs],
    top_n=5,
    model="rerank-multilingual-v3.0"
)

reranked_docs = [initial_docs[r.index] for r in results.results]
```

**优势**：无需本地 GPU，效果一流  
**劣势**：有费用，数据需发送到外部服务

---

## FlashRank（轻量级重排序）

适合对延迟敏感、资源受限的场景：

```python
from flashrank import Ranker, RerankRequest

# 极小的模型，速度很快
ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")

passages = [{"id": i, "text": doc.page_content} for i, doc in enumerate(initial_docs)]
rerank_request = RerankRequest(query=query, passages=passages)
results = ranker.rerank(rerank_request)

# 取前5
top_passages = results[:5]
```

---

## 重排序的进阶用法

### 1. 多字段重排序

当文档有多个字段时，对不同字段分别打分后加权：

```python
def multi_field_score(query, doc):
    title_score = reranker.predict([(query, doc.metadata["title"])])[0]
    content_score = reranker.predict([(query, doc.page_content)])[0]
    return 0.3 * title_score + 0.7 * content_score
```

### 2. 相关性阈值过滤

只保留相关性分数高于阈值的文档：

```python
def filtered_rerank(query, docs, threshold=0.5, top_n=5):
    pairs = [(query, doc.page_content) for doc in docs]
    scores = reranker.predict(pairs)
    
    # 过滤低相关性文档
    filtered = [
        (score, doc) for score, doc in zip(scores, docs)
        if score >= threshold
    ]
    
    if not filtered:  # 没有超过阈值的文档时降低要求
        filtered = list(zip(scores, docs))
    
    filtered.sort(key=lambda x: x[0], reverse=True)
    return [doc for _, doc in filtered[:top_n]]
```

### 3. 多样性重排序（MMR）

在相关性和多样性之间取平衡，避免结果高度冗余：

```python
def mmr_rerank(query_embedding, doc_embeddings, docs, 
               lambda_param=0.5, top_n=5):
    """最大边际相关性重排序"""
    selected = []
    remaining = list(range(len(docs)))
    
    # 第一个选最相关的
    scores = [cosine(query_embedding, e) for e in doc_embeddings]
    best_idx = max(remaining, key=lambda i: scores[i])
    selected.append(best_idx)
    remaining.remove(best_idx)
    
    # 后续迭代选择：相关性高 且 与已选结果差异大
    while len(selected) < top_n and remaining:
        mmr_scores = {}
        for idx in remaining:
            relevance = scores[idx]
            max_sim_to_selected = max(
                cosine(doc_embeddings[idx], doc_embeddings[sel])
                for sel in selected
            )
            mmr_scores[idx] = lambda_param * relevance - (1 - lambda_param) * max_sim_to_selected
        
        best_idx = max(mmr_scores, key=mmr_scores.get)
        selected.append(best_idx)
        remaining.remove(best_idx)
    
    return [docs[i] for i in selected]
```

---

## 性能 vs 效果权衡

| 配置 | 检索质量 | 延迟 | 成本 | 适用场景 |
|------|---------|------|------|---------|
| 无重排序 | ★★★ | 低 | 低 | 实时性要求高 |
| FlashRank | ★★★★ | 低-中 | 低 | 资源受限环境 |
| bge-reranker（CPU）| ★★★★ | 中 | 低 | 一般生产环境 |
| bge-reranker（GPU）| ★★★★ | 低 | 中 | 高并发生产环境 |
| Cohere Rerank API | ★★★★★ | 中 | 按量计费 | 快速上线 |

---

## 延伸阅读

- [混合检索](./hybrid-search)
- [上下文压缩](./contextual-compression)
- [第五章：重排序与集成（实战）](../05-brag-tutorial/05-reranking-ensemble)
