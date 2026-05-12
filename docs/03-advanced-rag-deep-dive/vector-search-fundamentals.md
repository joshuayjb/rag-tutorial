---
id: vector-search-fundamentals
title: 向量搜索基础
sidebar_label: 向量搜索基础
sidebar_position: 2
---

# 向量搜索基础

> 向量搜索（Vector Search）是 RAG 系统的核心基础设施。理解其原理，才能正确配置和优化整个检索系统。

## 什么是向量嵌入

**嵌入（Embedding）** 是将文本（或其他数据）映射到高维数值向量空间的技术。语义相近的文本，其向量在空间中的距离也更近。

```
"苹果手机"  → [0.23, -0.45, 0.78, ..., 0.12]  (1024维)
"iPhone"    → [0.25, -0.43, 0.75, ..., 0.11]  (1024维)
"香蕉"      → [-0.67, 0.23, -0.34, ..., 0.89] (1024维)

cos_sim("苹果手机", "iPhone") ≈ 0.96  ← 非常接近
cos_sim("苹果手机", "香蕉")   ≈ 0.31  ← 较远
```

---

## 嵌入模型选型

### 模型架构

**Bi-Encoder（双塔模型）**
- 查询和文档分别独立编码
- 文档向量可预先计算存储
- 适合大规模检索的召回阶段

**Cross-Encoder（交叉编码模型）**
- 查询与文档拼接后联合编码
- 精度高，但无法预计算
- 适合精排（Reranking）阶段

### 主流嵌入模型对比

| 模型 | 维度 | 最大长度 | 中文效果 | 开源 |
|------|------|---------|---------|------|
| `bge-m3` | 1024 | 8192 | ★★★★★ | ✅ |
| `bge-large-zh-v1.5` | 1024 | 512 | ★★★★★ | ✅ |
| `Qwen3-Embedding` | 可变 | 32768 | ★★★★★ | ✅ |
| `text-embedding-3-large` | 3072 | 8191 | ★★★★ | ❌ |
| `nomic-embed-text` | 768 | 8192 | ★★★ | ✅ |
| `e5-mistral-7b` | 4096 | 32768 | ★★★ | ✅ |

### 使用示例

```python
from sentence_transformers import SentenceTransformer

# 加载中文嵌入模型
model = SentenceTransformer("BAAI/bge-m3")

# 批量向量化
sentences = ["RAG 技术入门", "检索增强生成", "向量数据库原理"]
embeddings = model.encode(sentences, normalize_embeddings=True)

print(f"向量维度：{embeddings.shape}")  # (3, 1024)
```

---

## 相似度计算

### 三种常用距离

**余弦相似度（Cosine Similarity）**

```
cos(θ) = (A · B) / (|A| × |B|)
```

- 值域：[-1, 1]，1 表示完全相同
- 对向量模长不敏感，适合文本检索
- **最常用**

**点积（Dot Product）**

```
A · B = Σ ai × bi
```

- 向量归一化后等同于余弦相似度
- 计算速度更快

**欧氏距离（Euclidean Distance / L2）**

```
d = sqrt( Σ (ai - bi)² )
```

- 距离越小越相似
- 对绝对数值敏感，图像领域常用

:::tip 选择建议
文本检索场景统一使用 **余弦相似度** 或 **归一化后的点积**，效果基本一致，后者计算更快。
:::

---

## 近似最近邻（ANN）算法

当文档规模超过数万时，精确搜索（暴力计算所有距离）变得不可接受。ANN 算法以少量精度损失换取大幅速度提升。

### HNSW（分层可导航小世界图）

目前最流行的 ANN 算法，大多数向量数据库的默认选择。

**原理**：
- 构建多层图结构，上层稀疏，下层密集
- 搜索时从上层开始，逐层向下细化
- 类似"地图导航"：先找城市，再找区域，再找街道

```
第3层（稀疏）:  A ─────────────── F
第2层（中等）:  A ── B ─── D ── F ── H
第1层（密集）:  A─B─C─D─E─F─G─H─I─J
                        ↑
                   查询点从此入口
```

**关键参数**：
- `M`：每层每个节点的最大连接数（越大越准确，内存越大）
- `ef_construction`：构建时搜索候选数（越大越准确，构建越慢）
- `ef_search`：查询时搜索候选数（越大越准确，查询越慢）

```python
# Chroma 中配置 HNSW 参数
import chromadb

client = chromadb.Client()
collection = client.create_collection(
    name="documents",
    metadata={
        "hnsw:M": 16,               # 默认16
        "hnsw:ef_construction": 100, # 默认100
        "hnsw:ef": 50               # 查询时的候选数
    }
)
```

### IVF（倒排文件索引）

**原理**：
1. 用 K-Means 对所有向量聚类，得到若干质心
2. 存储时，每个向量归入最近质心的桶
3. 查询时，只搜索最近的几个质心对应的桶

```
质心1（体育类）: [doc_3, doc_7, doc_15, ...]
质心2（科技类）: [doc_1, doc_9, doc_22, ...]
质心3（政治类）: [doc_5, doc_11, doc_30, ...]
```

**适合场景**：超大规模（千万级），需要搜索速度 > 精度时

### PQ（乘积量化）

- 将高维向量压缩为紧凑编码
- 大幅减少内存占用（8-32倍压缩）
- 精度略有损失
- 通常与 IVF 组合使用（IVF+PQ）

---

## 向量数据库实战

### Chroma（开发首选）

```python
import chromadb
from chromadb.utils import embedding_functions

# 初始化（本地持久化）
client = chromadb.PersistentClient(path="./chroma_db")

# 使用自定义嵌入函数
emb_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-m3"
)

collection = client.get_or_create_collection(
    name="rag_docs",
    embedding_function=emb_fn,
    metadata={"hnsw:space": "cosine"}
)

# 添加文档
collection.add(
    documents=["文档内容1", "文档内容2"],
    metadatas=[{"source": "file1.pdf"}, {"source": "file2.pdf"}],
    ids=["doc1", "doc2"]
)

# 检索
results = collection.query(
    query_texts=["RAG 技术的核心原理"],
    n_results=5,
    where={"source": {"$eq": "file1.pdf"}}  # 元数据过滤
)
```

### Milvus（生产首选）

```python
from pymilvus import MilvusClient, DataType

client = MilvusClient("./milvus_demo.db")

# 创建 Collection
client.create_collection(
    collection_name="rag_docs",
    dimension=1024,
    metric_type="COSINE",
    index_params={
        "index_type": "HNSW",
        "M": 16,
        "efConstruction": 100,
    }
)

# 插入向量
data = [
    {"id": i, "vector": embeddings[i], "text": texts[i], "source": sources[i]}
    for i in range(len(texts))
]
client.insert(collection_name="rag_docs", data=data)

# 搜索
results = client.search(
    collection_name="rag_docs",
    data=[query_embedding],
    limit=10,
    search_params={"ef": 50},
    output_fields=["text", "source"]
)
```

---

## 向量搜索性能调优

### 影响检索质量的关键因素

1. **嵌入模型选择**：质量差异最大，优先选好模型
2. **分块策略**：块太大噪音多，块太小上下文不足
3. **Top-K 设置**：召回太少遗漏信息，太多噪音增加
4. **元数据过滤**：提前缩小搜索范围，大幅提速

### 常见问题排查

| 问题现象 | 可能原因 | 解决方案 |
|---------|---------|---------|
| 检索结果不相关 | 嵌入模型不适合当前语言/领域 | 换更合适的嵌入模型 |
| 明显相关文档未检索到 | Top-K 太小，分块破坏语义 | 增大 Top-K，优化分块 |
| 检索速度很慢 | 没有建立 ANN 索引，数据量大 | 配置 HNSW/IVF 索引 |
| 内存占用过大 | 向量维度高，数据量大 | 使用 PQ 量化，降维 |

---

## 延伸阅读

- [混合检索详解](./hybrid-search)
- [索引优化深入](./indexing-optimization)
- [Milvus BM25 混合检索实战](../04-advanced-rag-practice/milvus-bm25-hybrid-retrieval)
