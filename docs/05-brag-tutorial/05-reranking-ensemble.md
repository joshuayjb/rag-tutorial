---
id: 05-reranking-ensemble
title: 第五章：重排序与集成检索
sidebar_label: 第5章：重排序与集成
sidebar_position: 6
---

# 第五章：重排序与集成检索

> 本章介绍通过重排序和集成策略，将前四章的技术融合为一个高质量的完整 RAG 系统。

## 5.1 重排序实战

### Cross-Encoder 重排序

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

# 加载重排序模型
reranker_model = HuggingFaceCrossEncoder(
    model_name="BAAI/bge-reranker-v2-m3"
)
compressor = CrossEncoderReranker(model=reranker_model, top_n=5)

# 两阶段检索：粗召回 Top-20 → 精排 Top-5
two_stage_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectorstore.as_retriever(search_kwargs={"k": 20})
)

docs = two_stage_retriever.invoke("RAG 系统评估指标有哪些？")
print(f"精排后返回 {len(docs)} 个文档")
```

### 集成检索器（BM25 + 向量 + 重排序）

```python
from langchain.retrievers import EnsembleRetriever, BM25Retriever

# BM25 检索器
bm25_retriever = BM25Retriever.from_documents(documents, k=10)

# 向量检索器
vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

# 集成（BM25:向量 = 4:6）
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.4, 0.6]
)

# 在集成基础上加重排序
final_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=ensemble_retriever
)

docs = final_retriever.invoke("Milvus HNSW 索引配置参数")
```

---

## 5.2 CRAG 工作流（LangGraph）

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict

class RAGState(TypedDict):
    question: str
    documents: list
    generation: str
    need_web_search: bool

def retrieve(state):
    docs = final_retriever.invoke(state["question"])
    return {"documents": docs}

def grade_docs(state):
    """评估文档相关性"""
    grade_prompt = """文档：{doc}\n问题：{q}\n相关？(yes/no)："""
    filtered, need_web = [], False
    for doc in state["documents"]:
        res = llm.invoke(grade_prompt.format(
            doc=doc.page_content[:500], q=state["question"]
        )).content.lower()
        if "yes" in res:
            filtered.append(doc)
        else:
            need_web = True
    return {"documents": filtered, "need_web_search": need_web}

def web_search(state):
    # 此处接入 Tavily 等搜索工具
    results = search_tool.invoke(state["question"])
    from langchain_core.documents import Document
    extra = Document(page_content=results)
    return {"documents": state["documents"] + [extra]}

def generate(state):
    context = "\n\n".join([d.page_content for d in state["documents"]])
    answer = rag_chain.invoke({
        "context": context,
        "question": state["question"]
    })
    return {"generation": answer}

# 构建图
workflow = StateGraph(RAGState)
workflow.add_node("retrieve", retrieve)
workflow.add_node("grade_docs", grade_docs)
workflow.add_node("web_search", web_search)
workflow.add_node("generate", generate)

workflow.set_entry_point("retrieve")
workflow.add_edge("retrieve", "grade_docs")
workflow.add_conditional_edges(
    "grade_docs",
    lambda s: "web_search" if s["need_web_search"] else "generate"
)
workflow.add_edge("web_search", "generate")
workflow.add_edge("generate", END)

app = workflow.compile()
result = app.invoke({"question": "RAG 系统如何处理幻觉问题？"})
print(result["generation"])
```

---

## 5.3 完整 Advanced RAG Pipeline

将所有章节技术整合：

```python
class AdvancedRAGPipeline:
    """完整 Advanced RAG 系统"""
    
    def __init__(self, documents, embeddings_model, llm):
        self.llm = llm
        
        # 初始化各组件
        self.ensemble_retriever = self._build_ensemble(documents, embeddings_model)
        self.reranker = CrossEncoderReranker(
            model=HuggingFaceCrossEncoder("BAAI/bge-reranker-v2-m3"),
            top_n=5
        )
        self.final_retriever = ContextualCompressionRetriever(
            base_compressor=self.reranker,
            base_retriever=self.ensemble_retriever
        )
        self.rag_chain = self._build_chain()
    
    def _build_ensemble(self, documents, embeddings_model):
        bm25 = BM25Retriever.from_documents(documents, k=10)
        vs = Chroma.from_documents(documents, embeddings_model)
        return EnsembleRetriever(
            retrievers=[bm25, vs.as_retriever(search_kwargs={"k": 10})],
            weights=[0.4, 0.6]
        )
    
    def _build_chain(self):
        prompt = ChatPromptTemplate.from_template("""
基于以下参考文档回答问题。如无相关信息，请直接说明。

参考文档：
{context}

问题：{question}
回答（注明来源）：""")
        return prompt | self.llm | StrOutputParser()
    
    def query(self, question: str) -> dict:
        # 1. 查询改写
        rewritten = rewriter.invoke({"question": question})
        
        # 2. 混合检索 + 重排序
        docs = self.final_retriever.invoke(rewritten)
        
        # 3. 生成
        context = "\n\n".join([
            f"[{i+1}] {d.page_content}\n(来源: {d.metadata.get('source', '未知')})"
            for i, d in enumerate(docs)
        ])
        answer = self.rag_chain.invoke({
            "context": context,
            "question": question
        })
        return {
            "answer": answer,
            "sources": [d.metadata.get("source") for d in docs],
            "num_docs": len(docs)
        }

# 使用
pipeline = AdvancedRAGPipeline(documents, embeddings_model, llm)
result = pipeline.query("如何评估 RAG 系统的检索质量？")
print(result["answer"])
```

---

## 5.4 RAGAS 评估

```python
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
from datasets import Dataset

# 构建评估数据集
eval_data = {
    "question": ["RAG 是什么？", "如何优化检索精度？"],
    "answer": [pipeline.query(q)["answer"] for q in ["RAG 是什么？", "如何优化检索精度？"]],
    "contexts": [
        [d.page_content for d in final_retriever.invoke(q)]
        for q in ["RAG 是什么？", "如何优化检索精度？"]
    ],
    "ground_truth": [
        "RAG 是检索增强生成技术...",
        "优化检索精度可以通过混合检索、重排序...",
    ]
}

dataset = Dataset.from_dict(eval_data)
result = evaluate(
    dataset=dataset,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
)
print(result)
```

---

## 本章小结

至此，你已掌握构建完整 Advanced RAG 系统的所有核心技术：

| 章节 | 技术 | 作用 |
|------|------|------|
| 第1章 | 查询理解与改写 | 提升查询质量 |
| 第2章 | RAG Fusion + HyDE | 提高召回率 |
| 第3章 | 路由 + 自查询 | 精准导向数据源 |
| 第4章 | 父子文档 + 多向量 | 优化索引结构 |
| 第5章 | 重排序 + 集成 | 提升精排质量 |

---

## 延伸阅读

- [参考资源](./references)
- [RAG 项目实战分析](../06-rag-project-analysis/index)
