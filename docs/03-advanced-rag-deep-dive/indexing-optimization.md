---
id: indexing-optimization
title: 索引优化
sidebar_label: 索引优化
sidebar_position: 8
---

# 索引优化

> 索引是 RAG 系统的基础设施，合理的索引设计可以在不改变模型的情况下显著提升检索质量和速度。

## 索引优化的三个维度

```
┌──────────────────────────────────────────┐
│            索引优化维度                    │
├──────────────┬──────────────┬────────────┤
│   内容质量   │   结构设计   │  存储效率  │
│（什么进索引）│ （如何组织） │ （如何存储）│
└──────────────┴──────────────┴────────────┘
```

---

## 内容质量优化

### 1. 摘要索引（Summary Index）

为每块文档生成摘要，索引摘要向量，返回原始内容：

```python
from llama_index.core import SummaryIndex, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter

# 为每块生成摘要
summary_prompt = """请为以下文档片段生成一段简洁的摘要（50字以内），
摘要应包含该片段的核心信息点。

文档内容：{content}

摘要："""

def index_with_summaries(documents):
    indexed_data = []
    for doc in documents:
        summary = llm.invoke(summary_prompt.format(content=doc.page_content))
        indexed_data.append({
            "summary": summary,
            "original": doc.page_content,
            "metadata": doc.metadata
        })
    return indexed_data

# 用摘要向量检索，返回原文
```

### 2. 假设问题索引

为文档生成可能被问到的问题，用问题做索引：

```python
questions_prompt = """
请为以下文档片段生成 3-5 个用户可能会问的问题。
这些问题的答案应该可以在文档中找到。

文档：{content}

问题列表（每行一个）："""

# 将生成的问题和原文档关联存储
# 检索时：用户问题 → 匹配假设问题 → 返回对应原文档
```

### 3. 知识图谱索引

提取实体和关系，构建结构化知识：

```python
# 使用 LLM 提取三元组
extract_prompt = """从以下文本中提取所有的"主体-关系-客体"三元组。
格式：主体 | 关系 | 客体

文本：{text}

三元组："""

# 存储到图数据库（Neo4j/NetworkX）
# 支持多跳关系查询
```

---

## 结构设计优化

### 层级索引（Hierarchical Index）

```
文档层（粗粒度摘要）
    ↓
章节层（段落摘要）
    ↓
句子层（最小单元）

检索策略：
  先在文档层筛选 → 再在章节层精确 → 返回句子层
```

```python
from llama_index.core import DocumentSummaryIndex
from llama_index.core.node_parser import SentenceSplitter

# LlamaIndex 支持层级摘要索引
index = DocumentSummaryIndex.from_documents(
    documents,
    transformations=[SentenceSplitter(chunk_size=1024)],
    summary_query="这段文档的主要内容是什么？请用2-3句话概括。",
    show_progress=True
)
```

### 多向量索引

同一文档生成多种向量表示：

```python
# 为同一文档块生成3种向量
for doc in documents:
    # 1. 原始内容向量
    content_emb = embed(doc.page_content)
    
    # 2. 摘要向量（捕捉文档大意）
    summary = summarize(doc.page_content)
    summary_emb = embed(summary)
    
    # 3. 假设问题向量（捕捉文档能回答什么）
    questions = generate_questions(doc.page_content)
    question_embs = [embed(q) for q in questions]
    
    # 存储所有向量，都映射到同一原始文档
```

---

## 存储效率优化

### 向量量化

**标量量化（Scalar Quantization）**
- float32（4字节）→ int8（1字节）
- 4倍空间节省，精度损失约1-3%

**乘积量化（Product Quantization）**
- 将高维向量切分为多个子向量分别量化
- 8-32倍空间节省，检索精度略降

```python
# Faiss 中使用 PQ 压缩
import faiss

d = 1024  # 向量维度
m = 32    # 子空间数量（d 必须整除 m）
nbits = 8  # 每个子向量的编码位数

quantizer = faiss.IndexFlatIP(d)
index = faiss.IndexIVFPQ(quantizer, d, nlist=1000, m=m, nbits=nbits)
index.train(training_vectors)
index.add(all_vectors)
```

### 增量更新策略

```python
def incremental_update(vectorstore, new_documents, deleted_ids=None):
    """增量更新向量库"""
    # 删除过期文档
    if deleted_ids:
        vectorstore.delete(ids=deleted_ids)
    
    # 添加新文档
    if new_documents:
        # 检查是否已存在（按内容哈希去重）
        existing_hashes = get_existing_hashes(vectorstore)
        
        to_add = [
            doc for doc in new_documents
            if hash(doc.page_content) not in existing_hashes
        ]
        
        if to_add:
            vectorstore.add_documents(to_add)
    
    return vectorstore
```

---

## 索引优化检查清单

```
内容质量：
  □ 文档清洗是否充分？（去除页眉页脚、噪音字符）
  □ 分块策略是否适合内容类型？
  □ 是否为长文档生成摘要索引？
  □ 元数据是否完整？（来源、时间、类别）

结构设计：
  □ 是否考虑层级索引？
  □ 父子文档策略是否配置？
  □ 是否为特殊内容（表格、代码）单独处理？

存储效率：
  □ 向量维度是否合适？（过高浪费，过低损失精度）
  □ 是否配置合适的 ANN 索引？（HNSW/IVF）
  □ 大规模场景是否考虑 PQ 量化？
  □ 是否有增量更新机制？
```

---

## 延伸阅读

- [向量搜索基础](./vector-search-fundamentals)
- [父文档检索器](./parent-document-retriever)
- [第四章：索引与高级检索（实战）](../05-brag-tutorial/04-indexing-advanced-retrieval)
