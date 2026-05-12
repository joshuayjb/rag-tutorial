---
id: 04-key-projects-analysis
title: 核心 RAG 项目深度分析
sidebar_label: 核心项目分析
sidebar_position: 5
---

# 核心 RAG 项目深度分析

> 深度解析 LangChain、LlamaIndex、Dify 等核心项目的架构设计，提炼可借鉴的工程模式。

## LangChain RAG 架构分析

### 核心抽象层

LangChain 的 RAG 系统建立在以下核心抽象上：

```
BaseRetriever          ← 所有检索器的基类
    ├── VectorStoreRetriever
    ├── BM25Retriever
    ├── EnsembleRetriever
    ├── MultiQueryRetriever
    ├── ParentDocumentRetriever
    └── ContextualCompressionRetriever

BaseDocumentCompressor  ← 所有压缩器/重排序器的基类
    ├── LLMChainExtractor
    ├── LLMChainFilter
    ├── EmbeddingsFilter
    └── CrossEncoderReranker
```

### LCEL（LangChain Expression Language）

LangChain 引入 LCEL 管道语法，使 RAG 链的组合极为灵活：

```python
# 传统写法（繁琐）
def rag_query(question):
    docs = retriever.get_relevant_documents(question)
    context = format_docs(docs)
    messages = prompt.format_messages(context=context, question=question)
    response = llm(messages)
    return output_parser.parse(response)

# LCEL 写法（简洁，支持流式/异步/批处理）
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 使用（支持同步/异步/流式）
answer = rag_chain.invoke("问题")
async_answer = await rag_chain.ainvoke("问题")
for chunk in rag_chain.stream("问题"):
    print(chunk, end="", flush=True)
```

**设计亮点：**
1. **组合性**：每个组件都是 Runnable，可任意组合
2. **一致性接口**：`invoke/ainvoke/stream/batch` 统一
3. **可观测性**：内置 LangSmith 追踪支持

### LangGraph 的状态机设计

LangGraph 用有向图表示 RAG 工作流：

```python
# 状态定义（明确的数据流）
class State(TypedDict):
    question: str
    context: list[Document]
    answer: str

# 节点（纯函数）
def retrieve(state: State) -> State:
    return {"context": retriever.invoke(state["question"])}

def generate(state: State) -> State:
    docs_content = "\n\n".join(doc.page_content for doc in state["context"])
    messages = prompt.invoke({"question": state["question"], "context": docs_content})
    response = llm.invoke(messages)
    return {"answer": response.content}

# 图构建（声明式）
graph_builder = StateGraph(State).add_sequence([retrieve, generate])
graph_builder.add_edge(START, "retrieve")
graph = graph_builder.compile()
```

**设计亮点：**
1. **状态显式化**：每步数据变化清晰可追踪
2. **条件分支**：支持复杂的条件路由逻辑
3. **人工介入点**（Human-in-the-loop）：支持在关键节点暂停等待确认
4. **持久化**：支持工作流状态存档/恢复

---

## LlamaIndex 架构分析

### 核心概念

LlamaIndex 围绕以下核心概念构建：

```
Node（文档节点）
    └── TextNode / ImageNode / TableNode

Index（索引）
    ├── VectorStoreIndex    ← 最常用
    ├── SummaryIndex        ← 适合摘要任务
    ├── KnowledgeGraphIndex ← 图索引
    └── DocumentSummaryIndex

QueryEngine（查询引擎）
    ├── RetrieverQueryEngine
    ├── RouterQueryEngine    ← 多索引路由
    └── SubQuestionQueryEngine ← 问题分解

Retriever（检索器）
    ├── VectorIndexRetriever
    ├── BM25Retriever
    └── AutoMergingRetriever ← 类似父文档检索
```

### 独特的 Node Postprocessor

LlamaIndex 的后处理管道设计值得借鉴：

```python
from llama_index.core.postprocessor import (
    SimilarityPostprocessor,
    KeywordNodePostprocessor,
    LLMRerank,
    SentenceTransformerRerank,
)
from llama_index.core.query_engine import RetrieverQueryEngine

# 多阶段后处理管道
query_engine = RetrieverQueryEngine(
    retriever=retriever,
    node_postprocessors=[
        # 1. 相似度过滤（低于 0.7 的过滤掉）
        SimilarityPostprocessor(similarity_cutoff=0.7),
        # 2. 关键词过滤（必须包含关键词）
        KeywordNodePostprocessor(required_keywords=["RAG"]),
        # 3. LLM 重排序
        SentenceTransformerRerank(
            model="BAAI/bge-reranker-v2-m3",
            top_n=5
        ),
    ]
)
```

### SubQuestion 查询分解

LlamaIndex 的 SubQuestion 引擎是处理复杂问题的利器：

```python
from llama_index.core.tools import QueryEngineTool, ToolMetadata
from llama_index.core.query_engine import SubQuestionQueryEngine

# 多个专业知识源
tools = [
    QueryEngineTool(
        query_engine=rag_docs_engine,
        metadata=ToolMetadata(
            name="rag_docs",
            description="RAG 技术文档，包括原理、算法、实现"
        ),
    ),
    QueryEngineTool(
        query_engine=case_studies_engine,
        metadata=ToolMetadata(
            name="case_studies",
            description="RAG 应用案例和实战经验"
        ),
    ),
]

# SubQuestion 引擎自动分解复杂问题
sub_question_engine = SubQuestionQueryEngine.from_defaults(
    query_engine_tools=tools,
    verbose=True
)

response = sub_question_engine.query(
    "对比 LangChain 和 LlamaIndex 在 RAG 场景的优缺点，并给出选型建议"
)
# 内部自动分解为：
# Sub Q 1: LangChain 在 RAG 场景的优缺点？ → rag_docs
# Sub Q 2: LlamaIndex 在 RAG 场景的优缺点？ → rag_docs
# Sub Q 3: 有哪些实际项目的选型经验？ → case_studies
# → 综合以上答案生成最终回答
```

---

## Dify 架构分析

### 核心架构

```
用户/API
    ↓
Nginx（反向代理）
    ↓
API Server（FastAPI）
    ├── 工作流引擎（Workflow Engine）
    ├── RAG Pipeline
    └── 模型管理（Model Manager）
    ↓
存储层
    ├── PostgreSQL（元数据、对话历史）
    ├── Redis（缓存、队列）
    └── Weaviate/pgvector（向量存储）
```

### 工作流引擎设计亮点

Dify 的工作流是可视化 DAG（有向无环图），每个节点支持：
- LLM 调用节点
- 知识库检索节点
- 代码执行节点
- HTTP 请求节点
- 条件判断节点
- 循环节点

**工程亮点：**
1. **节点隔离**：每个节点独立执行，错误不扩散
2. **变量传递**：节点间通过显式变量传递数据
3. **可视化调试**：每个节点的输入输出可实时查看
4. **版本管理**：工作流支持版本控制和回滚

---

## 可借鉴的设计模式

### 模式1：两阶段检索（Recall + Rerank）

几乎所有生产级系统都采用：

```
粗召回（快，高召回率）→ 精排（准，高精确率）
  Bi-Encoder          Cross-Encoder
  Top-50              Top-5
```

### 模式2：抽象基类 + 具体实现

保持接口一致，方便替换组件：

```python
class BaseRetriever(ABC):
    @abstractmethod
    def retrieve(self, query: str) -> list[Document]: ...

class VectorRetriever(BaseRetriever):
    def retrieve(self, query: str): ...

class BM25Retriever(BaseRetriever):
    def retrieve(self, query: str): ...

class HybridRetriever(BaseRetriever):
    def __init__(self, retrievers: list[BaseRetriever], weights: list[float]): ...
    def retrieve(self, query: str): ...  # 融合各子检索器
```

### 模式3：Pipeline + Middleware

可插拔的中间件处理：

```python
class RAGPipeline:
    def __init__(self):
        self.middlewares = []
    
    def use(self, middleware):
        self.middlewares.append(middleware)
        return self  # 支持链式调用
    
    def run(self, query: str) -> str:
        context = {"query": query, "docs": [], "answer": ""}
        for mw in self.middlewares:
            context = mw(context)
        return context["answer"]

# 使用
pipeline = RAGPipeline()
    .use(query_rewriter)
    .use(hybrid_retriever)
    .use(reranker)
    .use(generator)
```

---

## 延伸阅读

- [Agent 能力扩展](./05-agent-capabilities)
- [从零到一 RAG 实战](../05-brag-tutorial/index)
