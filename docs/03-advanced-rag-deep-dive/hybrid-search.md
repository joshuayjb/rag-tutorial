---
id: hybrid-search
title: 混合检索
sidebar_label: 混合检索
sidebar_position: 6
---

# 混合检索（Hybrid Search）

> 混合检索将稀疏检索（BM25）和稠密检索（向量）的优势结合，是当前生产环境中效果最稳定的检索方案。

## 两种检索的互补性

### 稠密检索（Dense Retrieval）- 向量搜索

**优势**：
- 理解语义，处理同义词、近义词
- 捕捉概念层面的相关性
- 对口语化表达友好

**劣势**：
- 对精确关键词（产品型号、人名、代码）不敏感
- 嵌入质量依赖于训练数据
- 新词汇可能未在训练集中出现

### 稀疏检索（Sparse Retrieval）- BM25/TF-IDF

**优势**：
- 精确关键词匹配，对专有名词极友好
- 无需训练，开箱即用
- 速度快，内存占用小

**劣势**：
- 无语义理解，无法处理同义词
- 对口语化或模糊查询效果差

### 典型案例说明

```
查询："iPhone 16 Pro Max 规格参数"

稀疏检索（BM25）：✅ 完美匹配，精确找到包含这几个词的文档
稠密检索（向量）：⚠️ 可能返回笼统的"苹果手机介绍"而非具体型号

查询："手机用起来卡顿怎么解决"

稠密检索（向量）：✅ 理解用户意图，返回"手机性能优化"相关文档  
稀疏检索（BM25）：⚠️ "卡顿"可能无法匹配到"性能优化"相关文档

结论：混合使用，取长补短 ✅
```

---

## BM25 原理

BM25 是信息检索领域的经典算法：

```
BM25(q, d) = Σ IDF(qi) × [f(qi,d) × (k1+1)] / [f(qi,d) + k1 × (1 - b + b × |d|/avgdl)]
```

- `f(qi, d)`：词频，词 `qi` 在文档 `d` 中出现次数
- `|d|`：文档长度，`avgdl`：平均文档长度
- `k1`：词频饱和参数（通常 1.2-2.0）
- `b`：长度归一化参数（通常 0.75）

**IDF（逆文档频率）**：词越罕见，权重越高
```
IDF(qi) = ln( (N - n(qi) + 0.5) / (n(qi) + 0.5) + 1 )
```

---

## 实现方式

### 方式一：LangChain EnsembleRetriever

最简洁的实现方式：

```python
from langchain.retrievers import EnsembleRetriever, BM25Retriever
from langchain_chroma import Chroma

# 初始化 BM25 检索器
bm25_retriever = BM25Retriever.from_documents(
    documents,
    k=10  # 返回 Top-10
)

# 初始化向量检索器
vectorstore = Chroma.from_documents(documents, embedding_model)
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

# 混合（权重可调）
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.4, 0.6]  # BM25:向量 = 4:6
)

docs = ensemble_retriever.invoke("RAG 系统的核心组件")
```

### 方式二：Milvus 原生混合检索

Milvus 内置 BM25 + 向量混合检索：

```python
from pymilvus import MilvusClient, AnnSearchRequest, RRFRanker

client = MilvusClient("./milvus.db")

# 创建支持混合检索的 Collection
schema = MilvusClient.create_schema()
schema.add_field("id", DataType.INT64, is_primary=True)
schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=1024)
schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
schema.add_field("text", DataType.VARCHAR, max_length=65535)

# 分别构建稠密和稀疏索引
index_params = MilvusClient.prepare_index_params()
index_params.add_index("dense_vector", index_type="HNSW", metric_type="COSINE")
index_params.add_index("sparse_vector", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")

client.create_collection("hybrid_docs", schema=schema, index_params=index_params)

# 混合检索
dense_req = AnnSearchRequest(
    data=[query_dense_embedding],
    anns_field="dense_vector",
    param={"metric_type": "COSINE"},
    limit=10
)

sparse_req = AnnSearchRequest(
    data=[query],  # BM25 直接用文本
    anns_field="sparse_vector",
    param={"metric_type": "BM25"},
    limit=10
)

results = client.hybrid_search(
    collection_name="hybrid_docs",
    reqs=[dense_req, sparse_req],
    ranker=RRFRanker(k=60),  # RRF 融合
    limit=5,
    output_fields=["text"]
)
```

### 方式三：Weaviate 混合检索

```python
import weaviate

client = weaviate.connect_to_local()
collection = client.collections.get("RAGDocs")

results = collection.query.hybrid(
    query="RAG 系统核心组件",
    alpha=0.7,   # 0=纯BM25, 1=纯向量, 0.7=偏向向量
    limit=5,
    return_metadata=weaviate.classes.query.MetadataQuery(score=True)
)
```

---

## 融合策略

### RRF（倒数排名融合）

对多路结果基于排名位置加权，不依赖分数的绝对值：

```python
def reciprocal_rank_fusion(
    results_list: list[list], 
    k: int = 60
) -> list:
    """
    k: 平滑系数，防止第1名的分数过高
       k=60 是经验最优值（Cormack et al., 2009）
    """
    fused_scores = {}
    
    for results in results_list:
        for rank, doc in enumerate(results):
            doc_id = doc.page_content
            if doc_id not in fused_scores:
                fused_scores[doc_id] = {"doc": doc, "score": 0}
            fused_scores[doc_id]["score"] += 1.0 / (rank + k)
    
    reranked = sorted(
        fused_scores.values(), 
        key=lambda x: x["score"], 
        reverse=True
    )
    return [item["doc"] for item in reranked]
```

### 加权线性融合

需要先对分数进行归一化：

```python
def weighted_fusion(dense_results, sparse_results, 
                    dense_weight=0.6, sparse_weight=0.4):
    """归一化后加权融合"""
    def normalize_scores(results_with_scores):
        if not results_with_scores:
            return []
        scores = [s for s, _ in results_with_scores]
        min_s, max_s = min(scores), max(scores)
        if max_s == min_s:
            return [(1.0, doc) for _, doc in results_with_scores]
        return [((s - min_s) / (max_s - min_s), doc) 
                for s, doc in results_with_scores]
    
    normalized_dense = normalize_scores(dense_results)
    normalized_sparse = normalize_scores(sparse_results)
    
    # 合并并计算加权分数
    combined = {}
    for score, doc in normalized_dense:
        combined[doc.page_content] = {"doc": doc, "score": dense_weight * score}
    for score, doc in normalized_sparse:
        key = doc.page_content
        if key in combined:
            combined[key]["score"] += sparse_weight * score
        else:
            combined[key] = {"doc": doc, "score": sparse_weight * score}
    
    return [v["doc"] for v in sorted(combined.values(), 
                                      key=lambda x: x["score"], 
                                      reverse=True)]
```

---

## 权重调优建议

| 场景特征 | 推荐权重（稀疏:稠密） |
|---------|---------------------|
| 技术文档，专有名词多 | 5:5 或 6:4 |
| 通用知识问答 | 3:7 |
| 法律/合规文档 | 5:5 |
| 对话式问答 | 2:8 |
| 代码检索 | 6:4 |

---

## 延伸阅读

- [索引优化](./indexing-optimization)
- [重排序策略](./reranking-strategies)
- [Milvus BM25 混合检索实战](../04-advanced-rag-practice/milvus-bm25-hybrid-retrieval)
- [Qwen3 Embedding + Milvus 实战](../04-advanced-rag-practice/qwen3-embedding-reranking-milvus)
