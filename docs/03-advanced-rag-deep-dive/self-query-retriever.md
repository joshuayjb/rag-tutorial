---
id: self-query-retriever
title: 自查询检索器
sidebar_label: 自查询检索器
sidebar_position: 10
---

# 自查询检索器（Self-Query Retriever）

> 自查询检索器让 LLM 自动从自然语言中提取结构化过滤条件，实现"语义检索 + 精确过滤"的组合。

## 核心思想

用户的自然语言查询往往隐含了过滤条件：

```
"2024 年发布的关于 RAG 的英文论文"
                ↓  LLM 解析
语义查询：RAG 技术
过滤条件：year = 2024, language = "english", type = "paper"
```

---

## 实现

```python
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain.chains.query_constructor.base import AttributeInfo

# 定义文档的元数据字段
metadata_field_info = [
    AttributeInfo(
        name="source",
        description="文档来源文件名",
        type="string",
    ),
    AttributeInfo(
        name="year",
        description="文档发布年份",
        type="integer",
    ),
    AttributeInfo(
        name="category",
        description="文档分类：tutorial/paper/blog/code",
        type="string",
    ),
    AttributeInfo(
        name="language",
        description="文档语言：zh/en",
        type="string",
    ),
]

document_content_description = "RAG 技术相关文档，包括教程、论文、博客文章"

retriever = SelfQueryRetriever.from_llm(
    llm=llm,
    vectorstore=vectorstore,
    document_contents=document_content_description,
    metadata_field_info=metadata_field_info,
    verbose=True,
    enable_limit=True  # 允许查询中指定返回数量
)

# 测试
docs = retriever.invoke("找 3 篇 2023 年以后的关于重排序的英文文章")
# 自动解析为：
# 语义查询："重排序 reranking"
# 过滤：year >= 2023, language = "en"
# 限制：limit = 3
```

---

## 支持的过滤操作符

```python
# 等于
{"source": {"$eq": "rag_tutorial.pdf"}}

# 不等于
{"category": {"$ne": "code"}}

# 大于/小于
{"year": {"$gt": 2022}}
{"year": {"$gte": 2023}}

# 包含（字符串）
{"title": {"$contains": "RAG"}}

# 逻辑组合
{"$and": [{"year": {"$gte": 2023}}, {"language": {"$eq": "zh"}}]}
{"$or": [{"category": "tutorial"}, {"category": "paper"}]}
```

---

## 使用场景

✅ **适合：**
- 文档有丰富且结构化的元数据
- 用户查询中经常包含过滤条件（时间、类型、作者等）
- 需要精确范围查询（如"最近 6 个月"）

⚠️ **不适合：**
- 元数据字段少或不规范
- 用户查询完全是语义性的，无过滤需求
- 对响应速度要求极高（LLM 解析有额外延迟）

---

## 最佳实践

1. **元数据设计先行**：在建立索引时就规划好元数据字段
2. **字段描述要清晰**：`AttributeInfo` 的 `description` 越准确，LLM 解析越可靠
3. **添加容错**：LLM 可能解析失败，需要 fallback 到普通语义检索

```python
# 容错处理
try:
    docs = self_query_retriever.invoke(query)
except Exception:
    # 降级到普通向量检索
    docs = vectorstore.similarity_search(query, k=5)
```

---

## 延伸阅读

- [第三章：路由与查询构建](../05-brag-tutorial/03-routing-query-construction)
- [混合检索](./hybrid-search)
