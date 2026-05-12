---
id: index
title: 深入 Advanced RAG
sidebar_label: 章节概览
sidebar_position: 1
---

# 深入 Advanced RAG

本章逐一深入 Advanced RAG 的各核心技术模块，从原理到实现，帮助你真正掌握每项技术的精髓。

## 本章内容

| 文章 | 核心技术 | 难度 |
|------|---------|------|
| [向量搜索基础](./vector-search-fundamentals) | 嵌入模型、ANN 算法、相似度计算 | ⭐⭐⭐ |
| [多查询检索策略](./multi-query-retrieval) | 查询扩展、多路召回、结果融合 | ⭐⭐⭐ |
| [HyDE 假设文档嵌入](./hyde-hypothetical-document) | 假设答案生成、语义空间对齐 | ⭐⭐⭐ |
| [重排序策略](./reranking-strategies) | Cross-Encoder、Cohere Reranker | ⭐⭐⭐ |
| [混合检索](./hybrid-search) | BM25 + 向量、RRF 融合 | ⭐⭐⭐⭐ |
| [上下文压缩](./contextual-compression) | LLM 提取、嵌入过滤 | ⭐⭐⭐ |
| [索引优化](./indexing-optimization) | HNSW、IVF、量化压缩 | ⭐⭐⭐⭐ |
| [父文档检索器](./parent-document-retriever) | 双层索引、子块检索返父块 | ⭐⭐⭐ |
| [自查询检索器](./self-query-retriever) | 元数据过滤、结构化查询 | ⭐⭐⭐ |
| [Corrective RAG](./corrective-rag) | 检索质量评估、动态修正 | ⭐⭐⭐⭐ |
| [Self-RAG](./self-rag) | 自反思标记、质量控制 | ⭐⭐⭐⭐⭐ |
| [Graph RAG](./graph-rag) | 知识图谱、社区摘要、全局查询 | ⭐⭐⭐⭐⭐ |

## 技术依赖关系

```
向量搜索基础 ──┐
               ├──→ 混合检索 ──┐
BM25/稀疏检索 ─┘              │
                               ├──→ 完整 Advanced RAG 系统
多查询检索 ────→ 结果融合 ────┤
                               │
重排序 ────────────────────────┘
```
