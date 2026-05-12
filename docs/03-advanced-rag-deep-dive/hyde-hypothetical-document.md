---
id: hyde-hypothetical-document
title: HyDE：假设文档嵌入
sidebar_label: HyDE 假设文档嵌入
sidebar_position: 4
---

# HyDE：假设文档嵌入（Hypothetical Document Embeddings）

> HyDE 是一种简洁而强大的查询增强技术，通过生成"假设性答案"来弥合查询向量与文档向量之间的语义鸿沟。

## 核心思想

### 传统向量检索的问题

在向量空间中，**问题** 和 **答案** 通常处于不同的语义位置：

```
向量空间示意：

        ● 文档："苹果公司2024年发布了iPhone 16系列..."
        ● 文档："iPhone 16的处理器采用A18芯片..."
        
  ↑ 语义距离

        ○ 查询："苹果最新手机是什么？"
```

查询是疑问句，文档是陈述句，即使语义相关，向量距离也可能较大。

### HyDE 的解决思路

先让 LLM 生成一个**假设性答案**（不要求准确，只要文体风格像文档即可），用假设答案的向量来检索：

```
查询："苹果最新手机是什么？"
    ↓
[LLM 生成假设答案]
    ↓
假设答案："苹果公司于2024年秋季发布了iPhone 16系列，
          采用A18芯片，搭载苹果智能（Apple Intelligence）..."
    ↓
[假设答案向量化]  ← 这个向量与真实文档的向量更接近！
    ↓
检索真实文档库
```

---

## 为什么 HyDE 有效？

**语义空间对齐原理：**

- 假设答案与真实文档使用相同的"语言风格"（陈述句、专业术语）
- 即使假设答案有错误，其向量表示仍然处于正确的语义区域
- LLM 生成的内容会自然包含相关专业术语，增强检索的精准度

---

## 实现方式

### 方式一：LangChain HyDEEmbeddings

```python
from langchain.embeddings import HypotheticalDocumentEmbedder
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# 基础嵌入模型
base_embeddings = OpenAIEmbeddings()

# LLM 用于生成假设文档
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

# HyDE 嵌入器：自动生成假设文档并向量化
hyde_embeddings = HypotheticalDocumentEmbedder.from_llm(
    llm=llm,
    base_embeddings=base_embeddings,
    custom_prompt=None  # 使用默认提示词
)

# 直接替换原始嵌入用于检索
vectorstore = Chroma(embedding_function=hyde_embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
```

### 方式二：手动实现

```python
from langchain.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

HYDE_PROMPT = ChatPromptTemplate.from_template("""
请根据以下问题，生成一段可能出现在专业文档或教程中的回答段落。
要求：
1. 使用陈述句，像文档内容而非问答形式
2. 包含相关专业术语
3. 100-200 字左右
4. 不需要完全准确，重点是风格和术语

问题：{question}

文档片段：""")

# 生成假设文档
hyde_chain = HYDE_PROMPT | llm | StrOutputParser()

def hyde_retriever(query: str, k: int = 5):
    # 生成假设文档
    hypothetical_doc = hyde_chain.invoke({"question": query})
    
    # 用假设文档检索
    docs = vectorstore.similarity_search(hypothetical_doc, k=k)
    return docs

# 使用
results = hyde_retriever("RAG 系统中如何处理文档分块？")
```

---

## HyDE 的变体

### 多假设文档（Multi-HyDE）

生成多个假设答案取并集，进一步提高召回：

```python
def multi_hyde_retriever(query: str, n_hypothetical: int = 3, k: int = 5):
    # 生成多个假设文档（温度稍高，增加多样性）
    hypothetical_docs = []
    for _ in range(n_hypothetical):
        doc = hyde_chain.invoke({"question": query})
        hypothetical_docs.append(doc)
    
    # 对每个假设文档检索
    all_results = []
    for hyp_doc in hypothetical_docs:
        results = vectorstore.similarity_search(hyp_doc, k=k)
        all_results.extend(results)
    
    # 去重（按内容）
    seen = set()
    unique_results = []
    for doc in all_results:
        if doc.page_content not in seen:
            seen.add(doc.page_content)
            unique_results.append(doc)
    
    return unique_results[:k]
```

---

## 效果评估

### HyDE 适合的场景

✅ **效果提升明显：**
- 专业技术文档检索（医学、法律、工程）
- 跨语言场景（英文查询检索英文文档）
- 用户查询表述与文档差异较大时

⚠️ **效果有限或不适合：**
- 问题本身已经很精确（如精确关键词搜索）
- LLM 对该领域知识完全陌生（生成的假设文档质量差）
- 对延迟要求极高的场景（需要额外 LLM 调用）

### 对比测试结果

基于 BEIR 数据集的测试（InPars 论文）：

| 数据集 | 原始检索 | HyDE | 提升 |
|--------|---------|------|------|
| TREC-COVID | 0.595 | 0.644 | +8.2% |
| NFCorpus | 0.294 | 0.332 | +12.9% |
| DBPedia | 0.313 | 0.343 | +9.6% |

---

## 注意事项

1. **额外延迟**：HyDE 需要额外一次 LLM 调用，会增加 200-500ms 延迟
2. **成本增加**：每次查询多消耗一次 LLM token
3. **假设文档质量**：如果 LLM 对该领域一无所知，生成的假设文档质量差，可能反而降低检索效果
4. **组合使用**：HyDE 可以与多查询、混合检索等技术组合，效果更佳

---

## 延伸阅读

- [多查询检索策略](./multi-query-retrieval)
- [混合检索](./hybrid-search)
- 论文：[Precise Zero-Shot Dense Retrieval without Relevance Labels](https://arxiv.org/abs/2212.10496)
