---
id: 01-project-overview
title: 主流 RAG 项目总览
sidebar_label: 项目总览
sidebar_position: 2
---

# 主流 RAG 开源项目总览

## 项目全景图

```
RAG 开源生态
│
├── 框架类（Framework）
│   ├── LangChain      - 最广泛使用的 LLM 应用框架
│   ├── LlamaIndex     - 专注数据接入和 RAG 的框架
│   └── Haystack       - 企业级 NLP/RAG 管道框架
│
├── 向量数据库（Vector DB）
│   ├── Milvus         - 开源向量数据库，功能最全
│   ├── Chroma         - 轻量级，开发友好
│   ├── Qdrant         - Rust 实现，高性能
│   └── Weaviate       - 内置混合检索
│
├── 完整 RAG 应用（Full-stack）
│   ├── Dify           - 无代码/低代码 RAG 平台
│   ├── FastGPT        - 知识库问答平台
│   ├── QAnything      - 网易有道开源 RAG
│   └── RAGFlow        - Infiniflow 开源 RAG
│
└── 研究/实验性项目
    ├── graphrag       - 微软 Graph RAG
    ├── RAGAS          - RAG 评估框架
    └── FlashRAG       - RAG 研究工具包
```

---

## 框架类项目对比

### LangChain vs LlamaIndex

| 维度 | LangChain | LlamaIndex |
|------|-----------|------------|
| 定位 | 通用 LLM 应用框架 | 专注数据/RAG 框架 |
| RAG 支持 | 丰富，需组合使用 | 原生深度支持 |
| Agent 支持 | 强（LangGraph） | 中等 |
| 学习曲线 | 较陡 | 相对平缓 |
| 社区规模 | 最大（90k+ stars） | 大（35k+ stars） |
| 生产成熟度 | 高 | 高 |
| 中文支持 | 良好 | 良好 |
| 最佳场景 | 复杂 Agent 工作流 | 纯 RAG 场景 |

**选型建议：**
- 如果你的核心需求是 **RAG 知识库问答** → LlamaIndex
- 如果你需要 **复杂 Agent 工作流 + RAG** → LangChain + LangGraph
- 两者并不互斥，可以混用

---

## 完整应用类项目对比

### Dify

**特点：**
- 可视化工作流编排
- 支持 RAG + Agent + 多模型
- 提供 API 接口，方便集成
- 活跃的中文社区

**架构亮点：**
```
前端（Next.js） → API 层（Python FastAPI） → 工作流引擎 → 向量库（Weaviate/PGVector）
```

**适用场景：** 快速搭建企业知识库，无需深入开发

### FastGPT

**特点：**
- 中文友好，专注知识库 QA
- 支持问题引导、多轮对话
- 知识库管理界面完善

**适用场景：** 中文知识库对话应用

### QAnything（网易有道）

**特点：**
- 支持多格式文档（PDF、Word、PPT、图片）
- 内置 OCR、表格理解
- 提供本地部署方案

**架构亮点：**
- 基于 BCEmbedding 双语嵌入模型
- 内置 Reranking 优化
- 支持知识库隔离

### RAGFlow（Infiniflow）

**特点：**
- 深度文档理解（Layout Analysis）
- 支持复杂 PDF、表格、图表
- 基于 DeepDoc 文档处理引擎

**架构亮点：**
```
文档上传 → DeepDoc 解析 → 智能分块 → 向量化 → Elasticsearch + 向量混合检索
```

---

## 向量数据库选型指南

| 需求 | 推荐方案 |
|------|---------|
| 快速原型，本地开发 | Chroma |
| 生产环境，高并发 | Milvus |
| 已有 PostgreSQL | pgvector |
| 内置混合检索 | Weaviate 或 Milvus（2.4+）|
| 超高性能要求 | Qdrant |
| 全托管，快速上线 | Pinecone / Zilliz Cloud |

---

## 技术选型决策树

```
你的 RAG 项目类型？
│
├── 原型/POC ──→ LangChain + Chroma + OpenAI（最快上手）
│
├── 企业知识库（无代码）──→ Dify 或 FastGPT
│
├── 企业知识库（有开发能力）──→ LlamaIndex + Milvus + bge-m3
│
├── 复杂 Agent 工作流 ──→ LangGraph + Milvus
│
├── 中文场景优先 ──→ QAnything 或 RAGFlow（直接部署）
│
└── 研究/实验 ──→ FlashRAG 或自行搭建
```

---

## 延伸阅读

- [流水线深度解析](./02-pipeline-deep-dive)
- [核心项目源码分析](./04-key-projects-analysis)
