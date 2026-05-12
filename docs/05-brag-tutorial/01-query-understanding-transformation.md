---
id: 01-query-understanding-transformation
title: 第一章：查询理解与转换
sidebar_label: 第1章：查询理解与转换
sidebar_position: 2
---

# 第一章：查询理解与转换

> 用户的原始查询往往不是最优的检索输入。本章介绍如何通过查询分析和转换，提升检索质量。

## 1.1 为什么需要查询转换？

```python
# 用户实际输入
user_query = "这个库怎么用？"  # 模糊，缺乏上下文
user_query = "帮我找找那个关于向量的东西"  # 表达不清
user_query = "LangChain vs LlamaIndex 哪个好"  # 对比型，需要多方面信息

# 理想的检索查询
search_query_1 = "LangChain Python 库使用教程 快速入门"
search_query_2 = "向量数据库 嵌入 相似度搜索 原理"
search_query_3_a = "LangChain 核心功能特点优缺点"
search_query_3_b = "LlamaIndex 核心功能特点优缺点"
```

---

## 1.2 查询分析（Query Analysis）

### 识别查询类型

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import Optional, Literal

class QueryAnalysis(BaseModel):
    """查询分析结果"""
    query_type: Literal["factual", "comparison", "how_to", "exploratory"] = Field(
        description="查询类型：事实查询/对比查询/操作指南/探索性"
    )
    intent: str = Field(description="用户的核心意图")
    key_concepts: list[str] = Field(description="关键概念列表")
    requires_recent_info: bool = Field(description="是否需要最新信息")
    complexity: Literal["simple", "moderate", "complex"] = Field(
        description="查询复杂度"
    )

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
structured_llm = llm.with_structured_output(QueryAnalysis)

analyze_prompt = ChatPromptTemplate.from_template("""
分析以下用户查询，提取关键信息：

查询：{question}
""")

analyzer = analyze_prompt | structured_llm

# 测试
result = analyzer.invoke({"question": "LangChain 和 LlamaIndex 对比，哪个更适合生产环境？"})
print(result)
# QueryAnalysis(
#   query_type='comparison',
#   intent='选择适合生产环境的 RAG 框架',
#   key_concepts=['LangChain', 'LlamaIndex', '生产环境'],
#   requires_recent_info=True,
#   complexity='moderate'
# )
```

### 基于分析结果的自适应检索

```python
def adaptive_retrieve(question: str, retriever):
    """根据查询类型选择不同的检索策略"""
    analysis = analyzer.invoke({"question": question})
    
    if analysis.query_type == "comparison":
        # 对比型：为每个对象分别检索
        queries = [f"{concept} 特点优缺点" for concept in analysis.key_concepts]
        all_docs = []
        for q in queries:
            all_docs.extend(retriever.invoke(q))
        return all_docs
    
    elif analysis.complexity == "complex":
        # 复杂查询：先分解再检索
        return decompose_and_retrieve(question, retriever)
    
    else:
        # 简单查询：直接检索
        return retriever.invoke(question)
```

---

## 1.3 查询改写（Query Rewriting）

### 简单改写

```python
rewrite_prompt = ChatPromptTemplate.from_template("""
你是一个搜索查询优化专家。请将用户的自然语言问题改写为更适合文档检索的形式。

改写原则：
1. 使用专业术语替换口语化表达
2. 补充隐含的上下文
3. 去除不必要的疑问词
4. 保持核心语义不变

原始问题：{question}
改写后的检索查询（只输出查询本身，不要解释）：""")

rewriter = rewrite_prompt | llm | StrOutputParser()

# 测试
examples = [
    "RAG 怎么提高准确率",
    "embedding 模型哪个好",
    "向量库选哪个合适"
]
for q in examples:
    rewritten = rewriter.invoke({"question": q})
    print(f"原始：{q}")
    print(f"改写：{rewritten}\n")
# 原始：RAG 怎么提高准确率
# 改写：RAG 检索增强生成 准确率提升 优化方法 最佳实践
```

---

## 1.4 查询分解（Query Decomposition）

对于复杂问题，分解为多个可独立回答的子问题：

### 并行分解

```python
from langchain_core.output_parsers import BaseOutputParser

class SubQuestionParser(BaseOutputParser[list[str]]):
    def parse(self, text: str) -> list[str]:
        return [q.strip() for q in text.strip().split("\n") if q.strip()]

decompose_prompt = ChatPromptTemplate.from_template("""
请将以下复杂问题分解为 3-5 个简单的子问题。
每个子问题应该：
1. 可以独立回答
2. 所有子问题答案结合可以回答原问题
3. 每行只写一个问题，不加序号

复杂问题：{question}

子问题列表：""")

decomposer = decompose_prompt | llm | SubQuestionParser()

def decompose_and_retrieve(question: str, retriever):
    """分解查询并并行检索"""
    sub_questions = decomposer.invoke({"question": question})
    print(f"分解为 {len(sub_questions)} 个子问题：")
    for sq in sub_questions:
        print(f"  - {sq}")
    
    # 并行检索（每个子问题独立检索）
    all_docs = []
    seen = set()
    for sq in sub_questions:
        docs = retriever.invoke(sq)
        for doc in docs:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                all_docs.append(doc)
    
    return all_docs

# 测试
question = "如何为中文技术文档构建生产级 RAG 系统，包括选型、优化和评估？"
docs = decompose_and_retrieve(question, base_retriever)
```

### Step-Back 抽象

```python
step_back_prompt = ChatPromptTemplate.from_template("""
给定一个具体问题，请生成一个更抽象、更高层次的"退一步"问题，
以便可以检索到更宏观的背景知识。

具体问题：{question}
更高层次的问题（只输出问题本身）：""")

step_back_chain = step_back_prompt | llm | StrOutputParser()

def step_back_retrieve(question: str, retriever):
    """Step-Back：先检索宏观背景，再检索具体答案"""
    # 生成抽象问题
    abstract_question = step_back_chain.invoke({"question": question})
    
    # 检索宏观背景
    background_docs = retriever.invoke(abstract_question)
    
    # 检索具体答案
    specific_docs = retriever.invoke(question)
    
    # 合并（去重）
    all_docs = background_docs + [
        d for d in specific_docs 
        if d.page_content not in {b.page_content for b in background_docs}
    ]
    return all_docs
```

---

## 1.5 综合练习

将以上技术整合为一个智能查询处理器：

```python
class SmartQueryProcessor:
    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.analyzer = analyze_prompt | llm.with_structured_output(QueryAnalysis)
        self.rewriter = rewrite_prompt | llm | StrOutputParser()
        self.decomposer = decompose_prompt | llm | SubQuestionParser()
    
    def process(self, question: str) -> list:
        """智能查询处理"""
        # 1. 分析查询
        analysis = self.analyzer.invoke({"question": question})
        print(f"查询类型：{analysis.query_type}，复杂度：{analysis.complexity}")
        
        if analysis.complexity == "simple":
            # 简单查询：改写后直接检索
            query = self.rewriter.invoke({"question": question})
            return self.retriever.invoke(query)
        
        elif analysis.query_type == "comparison":
            # 对比查询：多角度检索
            return self._comparison_retrieve(analysis.key_concepts)
        
        else:
            # 复杂查询：分解后并行检索
            return decompose_and_retrieve(question, self.retriever)
    
    def _comparison_retrieve(self, concepts: list) -> list:
        all_docs = []
        seen = set()
        for concept in concepts:
            docs = self.retriever.invoke(f"{concept} 特性 优缺点 适用场景")
            for doc in docs:
                if doc.page_content not in seen:
                    seen.add(doc.page_content)
                    all_docs.append(doc)
        return all_docs

# 使用
processor = SmartQueryProcessor(retriever=base_retriever, llm=llm)
docs = processor.process("Milvus 和 Chroma 哪个更适合中小型项目？")
```

---

## 本章小结

本章介绍了查询转换的三种核心技术：

1. **查询分析**：理解用户意图，为后续处理提供依据
2. **查询改写**：将口语化查询规范化，提升检索精准度
3. **查询分解**：将复杂问题拆解，提升召回覆盖率

---

## 下一章

[第二章：RAG Fusion 与高级查询策略](./02-rag-fusion-advanced-query) — 学习多查询生成和 RAG Fusion 技术
