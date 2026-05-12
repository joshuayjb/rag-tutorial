---
id: introduction-to-rag
title: RAG 技术系统入门
sidebar_label: RAG 技术入门
sidebar_position: 2
---

# RAG 技术系统入门

> 本文系统梳理 RAG（检索增强生成）的完整技术栈，从数据处理到检索优化，全面覆盖每个关键环节。

## 一、RAG 系统整体架构

一个完整的 RAG 系统由两条主要流水线组成：

### 离线索引流水线（Indexing Pipeline）

```
原始文档（PDF/Word/网页/代码...）
    ↓
文档加载（Document Loaders）
    ↓
文本清洗与预处理
    ↓
文本分块（Text Splitting/Chunking）
    ↓
向量化（Embedding Models）
    ↓
存储到向量数据库（VectorStore）
```

### 在线检索流水线（Retrieval Pipeline）

```
用户查询（User Query）
    ↓
查询处理（Query Processing）
    ↓
检索（Retrieval）
    ↓
后处理（Post-processing：Reranking/Compression）
    ↓
生成（Generation with LLM）
    ↓
输出答案
```

---

## 二、文档加载与解析

### 支持的文档格式

| 格式 | 工具推荐 | 注意事项 |
|------|---------|---------|
| PDF | `PyMuPDF`、`pdfplumber` | 注意表格和图片的处理 |
| Word/DOCX | `python-docx` | 保留格式结构 |
| HTML/网页 | `BeautifulSoup`、`trafilatura` | 过滤导航栏等噪音 |
| Markdown | 直接解析，结构友好 | 利用标题层级 |
| 代码文件 | 按语言用 AST 解析 | 保留函数/类的完整性 |
| 数据库 | SQL 查询结果转文本 | 注意数据脱敏 |

### 关键挑战：PDF 解析

PDF 是最常见也最复杂的格式：
- **扫描件 PDF**：需 OCR（Tesseract、PaddleOCR）
- **包含表格**：`camelot` 或 `tabula` 专门处理表格
- **多栏布局**：注意阅读顺序问题
- **含公式/图表**：通常需要多模态处理

---

## 三、文本分块策略（Chunking）

分块是 RAG 质量的核心影响因素之一。

### 主要分块方法

#### 1. 固定大小分块（Fixed-size Chunking）

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,       # 每块字符数
    chunk_overlap=50,     # 相邻块重叠字符数（保留上下文连续性）
    separators=["\n\n", "\n", "。", " ", ""]
)
chunks = splitter.split_text(text)
```

**优点**：简单高效  
**缺点**：可能在语义中间截断

#### 2. 语义分块（Semantic Chunking）

基于语义相似度动态决定分块边界：
- 计算相邻句子的嵌入相似度
- 相似度骤降处即为分块点

```python
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

splitter = SemanticChunker(
    OpenAIEmbeddings(),
    breakpoint_threshold_type="percentile"
)
```

#### 3. 结构化分块

利用文档自身结构（Markdown 标题、段落、列表）：
- 保持语义完整性
- 更符合人类阅读习惯

#### 4. 父子分块（Parent-Child Chunking）

```
父块（较大，512-2048 tokens）：存储完整上下文
子块（较小，128-256 tokens）：用于精准语义匹配

检索时：用子块匹配 → 返回父块内容给 LLM
```

### 分块参数选择指南

| 场景 | 建议块大小 | 重叠率 |
|------|-----------|--------|
| 通用问答 | 512 tokens | 10% |
| 长文档摘要 | 1024-2048 tokens | 15% |
| 代码检索 | 函数/类为单位 | 0% |
| 对话历史 | 轮次为单位 | 0% |

---

## 四、向量化模型（Embedding Models）

### 主流模型对比

| 模型 | 维度 | 特点 | 适用场景 |
|------|------|------|---------|
| `text-embedding-3-large` (OpenAI) | 3072 | 高质量，闭源 | 英文为主 |
| `bge-large-zh` (BAAI) | 1024 | 中文最佳之一 | 中文场景 |
| `bge-m3` (BAAI) | 1024 | 多语言，支持稀疏+密集 | 多语言 |
| `nomic-embed-text` | 768 | 开源，性价比高 | 通用 |
| `Qwen3-Embedding` (Alibaba) | 可变 | 最新，效果优秀 | 中英文 |

### 选择建议

- **中文场景**：优先考虑 `bge-m3` 或 `Qwen3-Embedding`
- **英文场景**：`text-embedding-3-large` 或 `bge-large-en`
- **本地部署**：`bge-m3`（通过 Ollama 或 HuggingFace）
- **预算有限**：`nomic-embed-text`（免费且效果不错）

---

## 五、向量数据库（Vector Stores）

### 主流向量数据库对比

| 数据库 | 部署方式 | 特点 | 推荐场景 |
|--------|---------|------|---------|
| **Chroma** | 本地/云 | 轻量，开发友好 | 原型开发 |
| **FAISS** | 本地 | 极快，Meta 出品 | 大规模本地 |
| **Milvus** | 本地/云 | 功能丰富，企业级 | 生产环境 |
| **Weaviate** | 本地/云 | 内置混合检索 | 混合检索 |
| **Qdrant** | 本地/云 | Rust 实现，高性能 | 高性能需求 |
| **Pinecone** | 云服务 | 全托管，易用 | 快速上线 |
| **pgvector** | PostgreSQL 插件 | 与关系型 DB 结合 | 已有 PG 环境 |

### 核心功能对比

```
基本功能：相似度搜索（向量检索）
进阶功能：
  - 元数据过滤（Metadata Filtering）
  - 混合检索（稀疏 + 密集）
  - 多租户隔离
  - 实时增量更新
  - 水平扩展能力
```

---

## 六、检索策略

### 1. 稠密检索（Dense Retrieval）

基于向量相似度，捕获语义信息：

```python
# 查询向量化
query_vector = embedding_model.embed_query(query)

# 相似度搜索
results = vectorstore.similarity_search_with_score(
    query,
    k=10,  # 返回 Top-10
)
```

### 2. 稀疏检索（Sparse Retrieval / BM25）

基于关键词匹配，对精确词汇更敏感：

```python
from rank_bm25 import BM25Okapi

# 建立 BM25 索引
tokenized_corpus = [doc.split() for doc in corpus]
bm25 = BM25Okapi(tokenized_corpus)

# 检索
scores = bm25.get_scores(query.split())
```

### 3. 混合检索（Hybrid Search）

结合稠密和稀疏检索的优势：

```python
# RRF（倒数排名融合）
def reciprocal_rank_fusion(results_list, k=60):
    scores = {}
    for results in results_list:
        for rank, doc_id in enumerate(results):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (rank + k)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)
```

---

## 七、重排序（Reranking）

重排序是 RAG 质量提升的关键步骤，通过更精准的相关性评分对粗检索结果精排。

### Cross-Encoder vs Bi-Encoder

| | Bi-Encoder（向量检索） | Cross-Encoder（重排序） |
|---|---|---|
| 原理 | 查询和文档分别编码 | 查询+文档拼接后编码 |
| 速度 | 快（预计算文档向量） | 慢（实时计算） |
| 精度 | 中 | 高 |
| 用途 | 召回阶段 | 精排阶段 |

### 代码示例

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

# 加载重排序模型
model = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3")
compressor = CrossEncoderReranker(model=model, top_n=3)

# 构建重排序检索器
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectorstore.as_retriever(search_kwargs={"k": 10})
)
```

---

## 八、生成阶段优化

### 提示词工程（Prompt Engineering）

```python
RAG_PROMPT_TEMPLATE = """你是一个专业的问答助手。请根据以下参考资料回答用户问题。

参考资料：
{context}

用户问题：{question}

要求：
1. 仅根据参考资料中的信息作答，不要编造
2. 如果资料中没有相关信息，请直接说明
3. 回答要简洁、准确，附上信息来源

回答："""
```

### 上下文窗口管理

- **最大边际相关性（MMR）**：在相关性和多样性之间取平衡，避免冗余
- **上下文压缩**：提取关键句子，减少 token 消耗
- **动态 Top-K**：根据相关性分数动态决定返回数量

---

## 九、RAG 评估体系

### 核心评估维度

| 维度 | 评估指标 | 说明 |
|------|---------|------|
| 检索质量 | Recall@K、MRR、NDCG | 相关文档是否被召回 |
| 生成质量 | Faithfulness | 答案是否忠实于检索内容 |
| 答案质量 | Answer Relevance | 答案是否回答了问题 |
| 上下文质量 | Context Precision | 检索内容是否精准 |

### 评估框架

- **RAGAS**：专为 RAG 设计的评估框架，一键评估多个维度
- **TruLens**：可观测性平台，支持 RAG 链路追踪
- **DeepEval**：支持多种 LLM 评估指标

```python
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision

result = evaluate(
    dataset=eval_dataset,
    metrics=[faithfulness, answer_relevancy, context_precision]
)
```

---

## 小结

构建高质量 RAG 系统的关键要素：

1. **数据质量**：垃圾进垃圾出，文档解析和清洗至关重要
2. **分块策略**：根据内容类型选择合适的分块方式
3. **嵌入模型**：针对语言和场景选择最佳模型
4. **混合检索**：稀疏 + 稠密通常优于单一方法
5. **重排序**：是提升精度的低成本高回报手段
6. **持续评估**：建立评估体系，量化优化效果

---

## 参考资源

- [LangChain RAG 官方文档](https://python.langchain.com/docs/use_cases/question_answering/)
- [LlamaIndex 文档](https://docs.llamaindex.ai/)
- [RAGAS 评估框架](https://github.com/explodinggradients/ragas)
- [BEIR 检索评测基准](https://github.com/beir-cellar/beir)
