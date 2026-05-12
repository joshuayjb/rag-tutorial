---
id: 04-indexing-advanced-retrieval
title: 第四章：索引与高级检索
sidebar_label: 第4章：索引与高级检索
sidebar_position: 5
---

# 第四章：索引与高级检索

> 本章深入探讨如何通过优化索引策略来显著提升 RAG 系统的检索质量。

## 4.1 父文档检索器实战

### 完整配置

```python
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter

# 父文档切分器（较大块）
parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=200,
    separators=["\n## ", "\n### ", "\n\n", "\n", " "]
)

# 子文档切分器（用于索引）
child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=40,
)

# 初始化
vectorstore = Chroma(
    collection_name="child_chunks",
    embedding_function=embeddings_model,
    persist_directory="./chroma_db"
)
store = InMemoryStore()

parent_retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=store,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
    k=3,
)

# 索引文档
parent_retriever.add_documents(documents)
print(f"子块数：{vectorstore._collection.count()}")

# 检索（返回父文档）
docs = parent_retriever.invoke("RAG 重排序优化方法")
for i, doc in enumerate(docs):
    print(f"[{i+1}] {len(doc.page_content)} 字符：{doc.page_content[:150]}...")
```

---

## 4.2 多向量索引（Multi-Vector Retrieval）

为同一文档生成多种向量表示，全方位提升检索覆盖：

```python
from langchain.retrievers.multi_vector import MultiVectorRetriever
from langchain_core.documents import Document
import uuid

def create_multi_vector_retriever(documents, embeddings_model, llm):
    vectorstore = Chroma(
        collection_name="multi_vector",
        embedding_function=embeddings_model
    )
    store = InMemoryStore()
    retriever = MultiVectorRetriever(
        vectorstore=vectorstore,
        docstore=store,
        id_key="doc_id",
    )

    doc_ids = [str(uuid.uuid4()) for _ in documents]

    # 1. 摘要向量
    summaries = [
        llm.invoke(f"请用2-3句话总结：{doc.page_content}").content
        for doc in documents
    ]
    summary_docs = [
        Document(page_content=s, metadata={"doc_id": doc_id})
        for s, doc_id in zip(summaries, doc_ids)
    ]

    # 2. 假设问题向量
    question_docs = []
    for doc, doc_id in zip(documents, doc_ids):
        qs = llm.invoke(
            f"为以下文档生成3个可能的用户问题（每行一个）：\n{doc.page_content}"
        ).content.strip().split("\n")
        for q in qs[:3]:
            if q.strip():
                question_docs.append(
                    Document(page_content=q.strip(), metadata={"doc_id": doc_id})
                )

    # 将所有向量表示加入向量库
    retriever.vectorstore.add_documents(summary_docs + question_docs)
    # 原始文档存文档库
    retriever.docstore.mset(list(zip(doc_ids, documents)))

    return retriever

# 检索时：通过摘要/问题匹配 → 返回原始文档
multi_retriever = create_multi_vector_retriever(documents, embeddings_model, llm)
docs = multi_retriever.invoke("如何选择合适的向量维度？")
```

---

## 4.3 混合索引策略选择

| 策略 | 适用场景 | 优势 | 注意事项 |
|------|---------|------|---------|
| 固定大小分块 | 通用场景 | 简单高效 | 可能截断语义 |
| 父子文档 | 精准检索需完整上下文 | 两全其美 | 存储翻倍 |
| 多向量索引 | 多角度查询需求 | 召回率高 | 构建成本高 |
| 语义分块 | 内容结构化强 | 保留语义完整性 | 计算量大 |
| 层级索引 | 大规模文档集 | 支持宏观/微观查询 | 实现复杂 |

---

## 4.4 知识精炼（Knowledge Refinement）

对检索结果进行 LLM 精炼，提取最相关的知识点：

```python
def knowledge_refinement(query: str, docs: list, llm) -> list:
    """对检索结果进行知识精炼"""
    refine_prompt = """查询：{query}
文档：{document}

请提取文档中与查询直接相关的信息（只保留相关部分）："""

    refined = []
    for doc in docs:
        result = llm.invoke(
            refine_prompt.format(query=query, document=doc.page_content)
        ).content
        if len(result.strip()) > 50:
            refined.append(Document(
                page_content=result,
                metadata=doc.metadata
            ))
    return refined
```

---

## 本章小结

1. **父文档检索**：小块匹配、大块返回，检索精度与上下文兼顾
2. **多向量索引**：摘要 + 假设问题 + 原文，多角度覆盖
3. **知识精炼**：检索后 LLM 提取，减少噪音

---

## 下一章

[第五章：重排序与集成](./05-reranking-ensemble)
