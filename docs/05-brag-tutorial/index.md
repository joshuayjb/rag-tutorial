---
id: index
title: 从零到一 RAG 实战
sidebar_label: 章节概览
sidebar_position: 1
---

# 从零到一 RAG 实战

本系列教程参考 LangChain 官方的 RAG 系列课程，从最基础的查询处理到高级检索和重排序，循序渐进地构建一个完整的 Advanced RAG 系统。

## 系列目录

| 章节 | 主题 | 核心技术 |
|------|------|---------|
| [第一章](./01-query-understanding-transformation) | 查询理解与转换 | 查询分析、改写、分解 |
| [第二章](./02-rag-fusion-advanced-query) | RAG Fusion 与高级查询 | 多查询、HyDE、RAG Fusion |
| [第三章](./03-routing-query-construction) | 路由与查询构建 | 语义路由、自查询 |
| [第四章](./04-indexing-advanced-retrieval) | 索引与高级检索 | 父子文档、多向量索引 |
| [第五章](./05-reranking-ensemble) | 重排序与集成 | Cross-Encoder、集成检索 |
| [参考资源](./references) | 延伸学习资源 | 论文、工具、数据集 |

## 最终目标系统

完成本系列后，你将构建出一个具备以下能力的 RAG 系统：

```
查询处理：自动改写 + 多查询扩展 + 语义路由
    ↓
检索阶段：混合检索（向量 + BM25）+ 父子文档策略
    ↓
后处理：Cross-Encoder 重排序 + 上下文压缩
    ↓
生成阶段：结构化输出 + 来源引用 + 幻觉检测
```

## 前置要求

- Python 3.10+
- OpenAI API Key（或本地 Ollama）
- 基础的 LangChain 使用经验

```bash
pip install langchain langchain-openai langchain-community
pip install chromadb faiss-cpu sentence-transformers
pip install langchain-experimental rank_bm25
```
