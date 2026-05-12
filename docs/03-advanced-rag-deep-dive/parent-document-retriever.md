---
id: parent-document-retriever
title: 父文档检索器
sidebar_label: 父文档检索器
sidebar_position: 9
---

# 父文档检索器（Parent Document Retriever）

> 父文档检索器通过双层索引策略，同时实现精准检索和丰富上下文，是 RAG 系统中最实用的优化之一。

## 核心问题：块大小的两难困境

| 块大小 | 优点 | 缺点 |
|--------|------|------|
| 小块（128 tokens） | 精准匹配，向量语义聚焦 | 上下文不足，语义截断 |
| 大块（1024 tokens） | 上下文丰富，完整语义 | 检索精度低，噪音多 |

**父文档检索器的解法**：小块索引 + 大块返回，鱼与熊掌兼得。

---

## 工作原理

```
索引阶段：
  父文档（1024 tokens）
    ├── 子块1（256 tokens）→ 向量化 → 存向量库
    ├── 子块2（256 tokens）→ 向量化 → 存向量库
    └── 子块3（256 tokens）→ 向量化 → 存向量库

检索阶段：
  用户查询 → 匹配最相关子块 → 找到对应父文档 → 返回父文档给 LLM
```

---

## 代码实现

### LangChain 实现

```python
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

# 父文档切分器（较大块）
parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=200
)

# 子文档切分器（用于索引，较小块）
child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=20
)

# 向量库存子块向量
vectorstore = Chroma(
    collection_name="child_chunks",
    embedding_function=embedding_model
)

# 内存/磁盘存储父文档
store = InMemoryStore()

retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)

# 添加文档
retriever.add_documents(documents)

# 检索（自动返回父文档）
docs = retriever.invoke("RAG 的检索优化策略")
print(f"返回 {len(docs)} 个父文档，每个约 2000 tokens")
```

### 持久化存储版本

```python
from langchain.storage import LocalFileStore
from langchain.storage._lc_store import create_kv_docstore

# 使用本地文件持久化父文档
local_store = LocalFileStore("./parent_docs_store")
docstore = create_kv_docstore(local_store)

retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=docstore,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)
```

---

## 变体：完整文档检索

不做父切分，子块映射到完整原始文档：

```python
# 不设置 parent_splitter，则返回完整文档
retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=child_splitter,
    # parent_splitter=None  ← 不设置
)
```

适合文档本身不太长（< 4096 tokens）的场景。

---

## 参数调优建议

| 参数 | 建议值 | 说明 |
|------|--------|------|
| 父块大小 | 1024-2048 | 提供足够上下文 |
| 子块大小 | 200-400 | 精准语义匹配 |
| 父子重叠 | 10-20% | 保持语义连续 |
| 子块 Top-K | 10-20 | 足够候选后去重 |

---

## 与其他技术组合

**父文档检索 + 重排序**（推荐组合）：

```python
# 先用父文档检索召回
parent_docs = parent_retriever.invoke(query)  # 召回 Top-5 父文档

# 再用重排序精选
reranked = reranker.rerank(query, parent_docs, top_n=3)
```

---

## 延伸阅读

- [向量搜索基础](./vector-search-fundamentals)
- [自查询检索器](./self-query-retriever)
- [第四章：索引与高级检索](../05-brag-tutorial/04-indexing-advanced-retrieval)
