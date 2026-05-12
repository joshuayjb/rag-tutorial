---
id: rag-charts-reference
title: RAG 架构与技术图谱
sidebar_label: RAG 架构与技术图谱
sidebar_position: 7
---

# RAG 架构与技术图谱

> 全面了解 RAG 系统的架构模式、技术栈、构建流程和关键技术

本页面收集了 RAG（检索增强生成）领域最重要的架构图表和技术参考，帮助你快速掌握 RAG 系统的全貌。

---

## RAG 架构模式

### 8 种主流 RAG 架构

![8种主流RAG架构](/img/rag-charts/rag-architectures.jpg)

这张图展示了 8 种主流的 RAG 架构模式，每种都有其独特的应用场景：

1. **Naive RAG（基础 RAG）** — 最简单的 RAG 实现，用户查询 → 嵌入 → 检索 → 生成
2. **Multimodal RAG（多模态 RAG）** — 支持多种数据源（文本、图像等）的 RAG 系统
3. **HyDE（假设文档嵌入）** — 先生成假设答案，再用假设答案检索相关文档
4. **Corrective RAG（纠正式 RAG）** — 通过评分和网络搜索来纠正检索结果
5. **Graph RAG（图 RAG）** — 利用知识图谱增强检索和推理能力
6. **Hybrid RAG（混合 RAG）** — 结合向量数据库和图数据库的优势
7. **Adaptive RAG（自适应 RAG）** — 根据查询复杂度动态选择检索策略
8. **Agentic RAG（代理式 RAG）** — 使用多个智能代理协同工作，支持复杂任务

### RAG 架构全景

![RAG架构全景](/img/rag-charts/rag-architectures-overview.jpg)

这张大图详细展示了各种 RAG 架构的内部工作流程和组件关系。

---

## 开源 RAG 技术栈

![开源RAG技术栈](/img/rag-charts/open-source-rag-stack.jpg)

构建 RAG 系统需要多个技术层的支持，这张图展示了每一层的开源工具选择：

### 数据处理（Ingest / Data Processing）

- **数据源工具**：Kubeflow, Apache Airflow, Apache Nifi
- **文档加载**：LangChain Document Loaders, Haystack Pipelines, Open Search

### 嵌入模型（Embedding Model）

- **开源模型**：HuggingFace Transformers, LLMWare, Nomic
- **句子编码**：Sentence Transformers, JinaAI, Cognita

### 检索与排序（Retrieval & Ranking）

- **检索工具**：FAISS, Haystack Retrievers, Weaviate
- **排序优化**：Elasticsearch KNN, JinaAI Rerankers

### 向量数据库（Vector Database）

- **专用向量 DB**：Milvus, Weaviate, PgVector, Chroma, Qdrant
- **传统 DB 扩展**：Elasticsearch, MongoDB, Open Search
- **知识图谱**：Weaviate, Neo4j, Terminus DB, DiffBot

### 大语言模型（LLMs）

- **开源模型**：LLaMA, Mistral, Gemma, Phi-2, Deepseek, Qwen

### LLM 框架

- **主流框架**：LangChain, CrewAI, LlamaIndex, HuggingFace, Haystack

### 前端框架

- **Web 框架**：NextJS, SvelteKit, StreamLit, VueJS

---

## 构建向量 RAG 的 9 个步骤

![构建向量RAG的9个步骤](/img/rag-charts/how-to-build-vector-rag.jpg)

这张图详细说明了从零开始构建一个生产级向量 RAG 系统的完整流程：

### 步骤 1：数据摄入与预处理（Ingest & Preprocess Data）

- **工具**：AI Search, Firecrawl, Watson Discovery, onefilellm, Gitingest, Databricks, IBM

### 步骤 2：分块（Split into Chunks）

- **工具**：LlamaIndex, NLTK, LangChain, Haystack
- **最佳实践**：优先使用语义感知分块，然后应用 token 约束；保留文档结构，避免 token 溢出

### 步骤 3：生成嵌入（Generate Embeddings）

- **模型**：llama-text-embed-v2, text-embedding-3-large, bge-reranker-v2-m3, cohere-rerank-3.5, e5-large-v2, pinecone-sparse-english-v0

### 步骤 4：存储到向量数据库（Store in Vector DB & Index）

- **向量数据库**：Pinecone, Weaviate, Elastic, pgvector, Milvus, Qdrant, FAISS
- **文档数据库**：MongoDB, Elastic, Open Search
- **知识图谱**：Weaviate, Neo4j, Terminus DB, DiffBot

### 步骤 5：检索（Retrieve）

- **检索方式**：向量检索（密集 / 语义）或文档检索（稀疏）
- **工具**：LlamaIndex, Haystack, LangChain
- **算法**：BM25（Best Matching 25）向量匹配，倒数排序融合（RRF）合并多个排序列表

### 步骤 6：编排流程（Orchestrate the Pipeline）

- **编排工具**：LangChain, Vertex AI, n8n, Haystack, Make, Flowise.ai

### 步骤 7：选择生成模型（Select LLMs for Generation）

- **LLM 网关**：Claude, Deepseek, Qwen3, Grok, Open Router
- **开源模型**：LLaMA, Mistral, Gemini, ChatGPT

### 步骤 8：添加可观测性（Add Observability）

- **监控工具**：Langfuse, Helicone, Portkey, Prompt Layer, Phoenix (Arize), Traceloop

### 步骤 9：评估检索与生成（Evaluate Retrieval & Generation）

**评估内容**：
- 单元测试
- 人工审查
- 基于模型的 A/B 测试

**持续改进**：
- 评估与管理
- 版本化管理
- 随时间自动改进模型

---

## 分块技术详解

分块（Chunking）是 RAG 系统中至关重要的预处理步骤，直接影响检索质量。合理的分块策略能显著提升 RAG 系统的检索准确率和生成质量。

### 分块策略全景

![分块策略全景](/img/rag-charts/chunking-strategies.jpg)

这张图全面展示了分块的两大类方法和多种高级技术：

#### Pre vs Post Chunking（前置分块 vs 后置分块）

**Pre-Chunking（前置分块 — Option #1）**

- **流程**：文档 → 分块 → 嵌入模型 → 向量数据库
- **特点**：将文档分割成较小的块（如 100 个 token），然后为每个块单独生成嵌入
- **优势**：实现简单，处理速度快
- **检索方式**：
  1. 通过语义相似度检索
  2. 增强上下文后输入提示模板
  3. 由大语言模型生成回答

**Post-Chunking（后置分块 — Option #2）**

- **流程**：文档 → 嵌入模型 → 分块 → 向量数据库
- **特点**：先将整个文档嵌入，然后在 LLM 上下文窗口中存储分块文档
- **优势**：保留文档的全局上下文信息，避免语义碎片化
- **检索方式**：
  1. 通过语义相似度检索整个文档
  2. 从检索到的文档中提取相关块
  3. 增强上下文后由大语言模型生成

#### Simple Chunking Techniques（简单分块技术）

**1. Fixed-Size Chunking（固定大小分块）**
- 将文本分割成固定大小的块，使用重叠（overlap）来保持上下文连续性
- 示例："Photosynthesis is one of nature's most vital processes" 被分成 3 个重叠的块

**2. Recursive Chunking（递归分块）**
- 定义分隔符层次结构（如段落 → 句子）
- 使用最高级别分隔符分割文本
- 如果块太大，使用下一级分隔符递归分割
- 重复此过程直至达到期望大小

**3. Document Based Chunking（基于文档的分块）**
- 识别自然的文档边界（如标题、子标题）
- 根据这些边界创建块
- 根据需要进一步分割过大的块
- 存储带有特殊标记的块以保留结构

#### Advanced Chunking Techniques（高级分块技术）

**1. Semantic Chunking（语义分块）**
- 对文本列表执行段落或句子的向量化
- 计算向量化句子之间的余弦距离
- 基于余弦距离计算句子组
- 合并和重组文本为块

**2. Agentic Chunking（代理分块）**
- 使用 AI 代理智能决定分块策略
- 根据文档类型和内容特征动态调整
- 可以处理复杂的文档结构

**3. Late Chunking（延迟分块）**
- 先对整个文档池化生成嵌入
- 保留上下文信息
- 将嵌入分块
- 嵌入整个文档，避免语义碎片化

**4. LLM-Based Chunking（基于 LLM 的分块）**
- 使用大语言模型分析文本
- 生成语义独立的命题（propositions）
- 示例：`"Alex visited the library. He loves reading."` → `"Alex visited the library."` + `"Alex loves reading."`

**5. Hierarchical Chunking（层次分块）**
- 创建文档的层次结构
- 父块包含多个子块
- 支持多级检索和上下文扩展

---

### 分块技术详细对比

![分块技术对比](/img/rag-charts/chunking-techniques.jpg)

下面是 6 种主要分块技术的详细对比：

| 技术 | 特点 | 优点 | 缺点 | 适用场景 |
|------|------|------|------|---------|
| **Fixed-Size** | 固定 token 数切分，可设重叠 | 简单，成本低 | 缺乏上下文感知，可能截断语义 | 快速原型验证 |
| **Recursive** | 按段落→句子层级递归切分 | 尊重文档结构，灵活 | 配置稍复杂 | 通用场景（推荐默认） |
| **Document-Based** | 按标题/章节等文档边界切分 | 完整保留逻辑结构 | 对无结构文档不适用 | HTML、Markdown、代码文件 |
| **Semantic** | 按语义相似度检测边界 | 保持语义完整性 | 计算成本较高 | 高质量要求场景 |
| **LLM-Based** | 用 LLM 生成语义独立命题 | 最高准确度 | 计算成本最高 | 极高质量要求 |
| **Late Chunking** | 全文嵌入后再分块 | 保留全局上下文 | 需要长上下文模型支持 | 长文档，语义碎片化严重时 |

**Late Chunking 原理**：

```
传统方法：先分块再单独嵌入每个块
  文档 → [块1] [块2] [块3] → 各自独立嵌入 → 向量数据库

Late Chunking：使用长上下文模型嵌入整个文档，再将 token 级嵌入分割并池化为块表示
  文档 → 长上下文模型 → token 级嵌入序列 → 按结构边界池化 → [块1嵌入] [块2嵌入] [块3嵌入]
  优势：每个块的嵌入包含整篇文档的上下文信息
```

---

## 选择建议

### 架构选择

| 场景 | 推荐架构 |
|------|---------|
| 快速验证、简单问答 | Naive RAG |
| 图文混合内容 | Multimodal RAG |
| 提升检索准确度 | Corrective RAG 或 Graph RAG |
| 多步推理、复杂任务 | Agentic RAG 或 Adaptive RAG |

### 分块策略选择

| 场景 | 推荐策略 |
|------|---------|
| 结构化文档（MD/HTML/代码） | Document-Based Chunking |
| 通用场景 | Semantic Chunking 或 Recursive Chunking |
| 高质量要求 | LLM-Based Chunking |
| 长文档、需要全局上下文 | Late Chunking |
| 快速原型 | Fixed-Size Chunking |

### 技术栈选择

根据团队技能、项目规模和预算，从上述开源技术栈中选择合适的工具组合：

| 场景 | 推荐组合 |
|------|---------|
| 初学者 | LangChain + OpenAI + Pinecone |
| Python 生态 | LlamaIndex + HuggingFace + Weaviate |
| 企业级 | Haystack + Custom Models + Elasticsearch |

---

> 来源：[rag.deeptoai.com](https://rag.deeptoai.com/docs/rag-charts-reference)
