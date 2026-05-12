---
id: 03-routing-query-construction
title: 第三章：路由与查询构建
sidebar_label: 第3章：路由与查询构建
sidebar_position: 4
---

# 第三章：路由与查询构建

> 当系统拥有多个知识源时，需要智能路由机制将查询导向最合适的数据源。本章介绍语义路由和结构化查询构建。

## 3.1 为什么需要路由？

```
多数据源场景：
  ┌─────────────────────────────────────────┐
  │              用户查询                    │
  └──────────────────┬──────────────────────┘
                     ↓ 路由决策
         ┌───────────┼───────────┐
         ↓           ↓           ↓
   产品文档库     技术文档库    FAQ 数据库
  （功能介绍）   （API/代码）  （常见问题）
```

不同的知识库存储不同类型的内容，智能路由可以：
- 减少跨库噪音干扰
- 提高检索精准度
- 降低计算成本（只搜索相关库）

---

## 3.2 语义路由（Semantic Routing）

### 基于嵌入的路由

```python
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
import numpy as np

embeddings = OpenAIEmbeddings()

# 定义每个数据源的典型查询示例
route_definitions = {
    "product_docs": [
        "产品有哪些功能",
        "如何使用某个特性",
        "界面操作步骤",
        "功能说明文档",
    ],
    "technical_docs": [
        "API 接口文档",
        "代码示例",
        "集成开发指南",
        "SDK 使用方法",
    ],
    "faq": [
        "常见错误怎么解决",
        "为什么出现这个问题",
        "遇到 xxx 报错",
        "这个功能不生效",
    ],
}

# 预计算每个路由的平均向量
route_embeddings = {}
for route_name, examples in route_definitions.items():
    emb_list = embeddings.embed_documents(examples)
    route_embeddings[route_name] = np.mean(emb_list, axis=0)

def semantic_route(query: str) -> str:
    """基于语义相似度的路由决策"""
    query_emb = np.array(embeddings.embed_query(query))
    
    best_route = None
    best_score = -1
    
    for route_name, route_emb in route_embeddings.items():
        score = np.dot(query_emb, route_emb) / (
            np.linalg.norm(query_emb) * np.linalg.norm(route_emb)
        )
        if score > best_score:
            best_score = score
            best_route = route_name
    
    print(f"路由决策：{query} → {best_route}（相似度: {best_score:.3f}）")
    return best_route

# 测试
queries = [
    "如何调用 embedding API？",       # → technical_docs
    "产品支持哪些语言？",              # → product_docs  
    "为什么我的查询返回空结果？",       # → faq
]
for q in queries:
    semantic_route(q)
```

### 基于 LLM 的路由（更精准）

```python
from pydantic import BaseModel
from typing import Literal

class RouteDecision(BaseModel):
    route: Literal["product_docs", "technical_docs", "faq", "general"]
    reason: str
    confidence: float

router_prompt = ChatPromptTemplate.from_template("""
你是一个智能查询路由器，负责将用户查询导向最合适的知识库。

可用知识库：
- product_docs：产品功能介绍、使用教程、界面说明
- technical_docs：API 文档、代码示例、集成指南、SDK
- faq：常见问题、错误排查、故障解决
- general：通用知识、不属于以上类别

用户查询：{question}

请决定将此查询路由到哪个知识库：""")

router = router_prompt | llm.with_structured_output(RouteDecision)

def llm_route(query: str) -> str:
    decision = router.invoke({"question": query})
    print(f"路由：{query}")
    print(f"  → {decision.route}（置信度: {decision.confidence:.2f}，原因: {decision.reason}）")
    return decision.route
```

### 多路由检索

```python
def multi_source_retrieve(question: str, retrievers: dict) -> list:
    """多数据源路由检索"""
    route = llm_route(question)
    
    if route in retrievers:
        return retrievers[route].invoke(question)
    else:
        # fallback: 搜索所有数据源
        all_docs = []
        for retriever in retrievers.values():
            all_docs.extend(retriever.invoke(question)[:2])
        return all_docs

# 使用
retrievers = {
    "product_docs": product_vectorstore.as_retriever(k=5),
    "technical_docs": tech_vectorstore.as_retriever(k=5),
    "faq": faq_vectorstore.as_retriever(k=5),
}

docs = multi_source_retrieve("如何使用 Python SDK 上传文件？", retrievers)
```

---

## 3.3 自查询（Self-Query）详解

自查询让 LLM 自动将自然语言中的过滤条件提取为结构化查询：

```python
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain.chains.query_constructor.base import AttributeInfo

# 定义文档元数据结构
metadata_field_info = [
    AttributeInfo(
        name="category",
        description="文章分类：'tutorial'（教程）、'paper'（论文）、'blog'（博客）、'code'（代码示例）",
        type="string",
    ),
    AttributeInfo(
        name="year",
        description="文章发布年份，如 2023、2024",
        type="integer",
    ),
    AttributeInfo(
        name="difficulty",
        description="难度级别：'beginner'（入门）、'intermediate'（进阶）、'advanced'（高级）",
        type="string",
    ),
    AttributeInfo(
        name="tags",
        description="技术标签，如 'RAG'、'vector-search'、'reranking'、'LangChain'",
        type="string",
    ),
    AttributeInfo(
        name="author",
        description="作者名称",
        type="string",
    ),
]

self_query_retriever = SelfQueryRetriever.from_llm(
    llm=llm,
    vectorstore=vectorstore,
    document_contents="RAG 技术相关教程、论文和博客文章",
    metadata_field_info=metadata_field_info,
    enable_limit=True,
    verbose=True,
)

# 测试
test_queries = [
    "找 3 篇 2024 年发布的入门级教程",
    "关于 reranking 的论文，按年份最新的",
    "LangChain 的代码示例",
    "难度在进阶以上的混合检索相关文章",
]

for q in test_queries:
    print(f"\n查询：{q}")
    try:
        docs = self_query_retriever.invoke(q)
        print(f"  找到 {len(docs)} 个结果")
        for doc in docs[:2]:
            print(f"  - {doc.metadata.get('title', 'No title')} ({doc.metadata.get('year')})")
    except Exception as e:
        print(f"  错误：{e}")
```

---

## 3.4 查询构建（Query Construction）

对于结构化数据（SQL 数据库），将自然语言转化为 SQL：

```python
from langchain.chains import create_sql_query_chain
from langchain_community.utilities import SQLDatabase

# 连接数据库
db = SQLDatabase.from_uri("sqlite:///rag_metrics.db")

# 自动生成 SQL
sql_chain = create_sql_query_chain(llm, db)

# 测试
questions = [
    "查询最近 7 天的平均检索延迟",
    "哪个文档被检索的次数最多？",
    "Faithfulness 分数低于 0.7 的问题有哪些？",
]

for q in questions:
    sql = sql_chain.invoke({"question": q})
    print(f"\n问题：{q}")
    print(f"SQL：{sql}")
```

---

## 3.5 路由 + 自查询组合

```python
def smart_retrieve(question: str, retrievers: dict) -> list:
    """智能检索：路由 + 自查询组合"""
    
    # Step 1: 路由决策
    route = llm_route(question)
    
    # Step 2: 根据路由选择检索策略
    if route == "technical_docs":
        # 技术文档使用自查询（可能有版本号、语言等过滤条件）
        return self_query_retriever.invoke(question)
    
    elif route == "faq":
        # FAQ 使用语义相似度（问题格式匹配）
        return retrievers["faq"].invoke(question)
    
    else:
        # 其他情况使用 RAG Fusion
        queries = generate_queries_chain.invoke({"question": question})
        all_results = parallel_retrieve(queries, retrievers.get(route, retrievers["general"]))
        return reciprocal_rank_fusion(all_results)
```

---

## 本章小结

本章介绍了查询路由和构建的关键技术：

1. **语义路由**：将查询导向最合适的知识库
2. **LLM 路由**：更智能的路由决策
3. **自查询**：从自然语言中提取结构化过滤条件
4. **SQL 查询构建**：自动将问题转化为数据库查询

---

## 下一章

[第四章：索引与高级检索](./04-indexing-advanced-retrieval)
