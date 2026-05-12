---
id: index
title: 实践 Advanced RAG
sidebar_label: 章节概览
sidebar_position: 1
---

# 实践 Advanced RAG

本章通过具体的技术实战，将前两章的理论知识落地到真实可运行的代码和项目中。

## 本章内容

| 文章 | 技术栈 | 核心技术 |
|------|--------|---------|
| [Elysia Agentic RAG](./elysia-agentic-rag) | TypeScript + Elysia | Agentic RAG 全栈实践 |
| [Milvus BM25 混合检索](./milvus-bm25-hybrid-retrieval) | Python + Milvus | 稀疏+稠密混合检索 |
| [Qwen3 Embedding + Milvus](./qwen3-embedding-reranking-milvus) | Python + Qwen3 | 最新嵌入与重排序模型 |
| [Dify + Ollama 智慧停车客服](./dify-ollama-parking-rag) | Dify + Ollama | 本地部署端到端智能客服 RAG |

## 实践环境准备

```bash
# Python 环境
pip install langchain langchain-community langchain-openai
pip install pymilvus chromadb sentence-transformers
pip install ragas  # 评估框架

# 可选：本地 LLM（Ollama）
# 下载：https://ollama.com
ollama pull qwen2.5:7b
ollama pull bge-m3  # 嵌入模型
```
