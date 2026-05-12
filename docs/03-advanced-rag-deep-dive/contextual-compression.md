---
id: contextual-compression
title: 上下文压缩
sidebar_label: 上下文压缩
sidebar_position: 7
---

# 上下文压缩（Contextual Compression）

> 检索到的文档往往包含大量与问题无关的内容，上下文压缩技术从中提取最相关的部分，减少噪音，节省 token。

## 核心思想

```
未压缩：
  文档全文（500 tokens）→ LLM
  其中只有 50 tokens 与问题相关

压缩后：
  提取相关句（50 tokens）→ LLM
  精准高效，节省 90% token
```

---

## 实现方式

### LLM 提取器（最精准）

```python
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain.retrievers import ContextualCompressionRetriever

# 使用 LLM 提取相关句子
compressor = LLMChainExtractor.from_llm(llm)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=base_retriever
)

compressed_docs = compression_retriever.invoke("RAG 的检索阶段包括哪些步骤？")
```

### LLM 过滤器（保留/丢弃整块）

```python
from langchain.retrievers.document_compressors import LLMChainFilter

# 过滤掉不相关的文档块（而非提取句子）
_filter = LLMChainFilter.from_llm(llm)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=_filter,
    base_retriever=base_retriever
)
```

### 嵌入过滤器（轻量快速）

无需 LLM，基于向量相似度过滤，速度更快：

```python
from langchain.retrievers.document_compressors import EmbeddingsFilter

embeddings_filter = EmbeddingsFilter(
    embeddings=embedding_model,
    similarity_threshold=0.76  # 相似度阈值
)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=embeddings_filter,
    base_retriever=base_retriever
)
```

### 组合压缩管道

先文本切分，再嵌入过滤，效果最佳：

```python
from langchain.retrievers.document_compressors import DocumentCompressorPipeline
from langchain_community.document_transformers import EmbeddingsRedundantFilter
from langchain.text_splitter import CharacterTextSplitter

# 组合管道
pipeline_compressor = DocumentCompressorPipeline(
    transformers=[
        CharacterTextSplitter(chunk_size=300, chunk_overlap=0, separator=". "),
        EmbeddingsRedundantFilter(embeddings=embedding_model),  # 去重
        EmbeddingsFilter(embeddings=embedding_model, similarity_threshold=0.76),
    ]
)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=pipeline_compressor,
    base_retriever=base_retriever
)
```

---

## 效果对比

| 压缩方式 | 精准度 | 速度 | 成本 | 推荐场景 |
|---------|--------|------|------|---------|
| LLM 提取器 | ★★★★★ | 慢 | 高 | 高质量需求 |
| LLM 过滤器 | ★★★★ | 慢 | 中 | 需要完整块 |
| 嵌入过滤器 | ★★★ | 快 | 低 | 高并发场景 |
| 组合管道 | ★★★★ | 中 | 低 | 通用推荐 |

---

## 注意事项

1. **LLM 提取器可能过度压缩**：有时会遗漏重要上下文，可以设置最小保留长度
2. **阈值调优**：嵌入过滤器的 `similarity_threshold` 需要根据实际数据调整
3. **延迟影响**：LLM 压缩增加额外延迟，高并发场景优先考虑嵌入过滤
4. **与重排序配合**：先重排序选出 Top-5，再压缩提取，效果最佳

---

## 延伸阅读

- [重排序策略](./reranking-strategies)
- [父文档检索器](./parent-document-retriever)
