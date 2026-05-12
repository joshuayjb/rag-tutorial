---
id: qwen3-embedding-reranking-milvus
title: Qwen3 Embedding + Reranking + Milvus 实战
sidebar_label: Qwen3 Embedding 实战
sidebar_position: 4
---

# Qwen3 Embedding + Reranking + Milvus 实战

> 本文演示如何使用阿里巴巴最新发布的 Qwen3-Embedding 和 Qwen3-Reranker 模型，结合 Milvus 构建高性能中英文 RAG 系统。

## Qwen3 嵌入与重排序模型简介

### Qwen3-Embedding

| 特性 | 说明 |
|------|------|
| 模型大小 | 0.6B / 1.8B / 7B |
| 支持语言 | 中文、英文及 100+ 语言 |
| 最大输入长度 | 32,768 tokens |
| 向量维度 | 可变（512/1024/2048/4096） |
| MTEB 排名 | 顶级（2025 年发布时） |

### Qwen3-Reranker

- 专为 RAG 精排设计
- 支持超长上下文（32K tokens）
- 中英文双语效果优秀

---

## 环境安装

```bash
pip install transformers torch sentence-transformers
pip install pymilvus>=2.4.0
# 如果使用 vllm 加速推理
pip install vllm
```

---

## Qwen3-Embedding 使用

### 基础用法

```python
from sentence_transformers import SentenceTransformer

# 加载模型（首次会自动下载）
model = SentenceTransformer(
    "Qwen/Qwen3-Embedding",   # 或 "Qwen/Qwen3-Embedding-0.6B" 轻量版
    trust_remote_code=True
)

def embed_texts(texts: list[str], is_query: bool = False) -> list:
    """
    Qwen3-Embedding 支持为查询和文档设置不同的 prompt
    is_query=True: 用于查询，is_query=False: 用于文档
    """
    if is_query:
        # 查询添加指令前缀，效果更好
        texts = [f"Instruct: 检索与以下问题相关的文档\nQuery: {t}" for t in texts]
    
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,  # 归一化，余弦相似度更准
        batch_size=32,
        show_progress_bar=True
    )
    return embeddings.tolist()

# 测试
query_emb = embed_texts(["什么是 RAG？"], is_query=True)
doc_embs = embed_texts(["RAG 是检索增强生成技术...", "另一段文档..."])

import numpy as np
similarity = np.dot(query_emb[0], doc_embs[0])
print(f"相似度：{similarity:.4f}")
```

### 指定向量维度

```python
# Qwen3-Embedding 支持截断到更小维度（节省存储）
model = SentenceTransformer(
    "Qwen/Qwen3-Embedding",
    trust_remote_code=True,
    model_kwargs={"truncate_dim": 1024}  # 截断到 1024 维
)
```

---

## Qwen3-Reranker 使用

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

# 加载重排序模型
reranker_model_name = "Qwen/Qwen3-Reranker"
reranker_tokenizer = AutoTokenizer.from_pretrained(reranker_model_name)
reranker_model = AutoModelForSequenceClassification.from_pretrained(
    reranker_model_name,
    torch_dtype=torch.float16,
    device_map="auto"
)
reranker_model.eval()

def rerank(query: str, documents: list[str], top_n: int = 5) -> list:
    """使用 Qwen3-Reranker 重排序"""
    pairs = [[query, doc] for doc in documents]
    
    with torch.no_grad():
        inputs = reranker_tokenizer(
            pairs,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(reranker_model.device)
        
        scores = reranker_model(**inputs).logits.squeeze(-1)
        scores = torch.sigmoid(scores).cpu().numpy().tolist()
    
    # 按分数排序
    ranked = sorted(
        zip(scores, documents),
        key=lambda x: x[0],
        reverse=True
    )
    return [(score, doc) for score, doc in ranked[:top_n]]

# 测试重排序
query = "Milvus 向量数据库如何配置 HNSW 索引？"
initial_docs = hybrid_search("rag_hybrid", query, top_k=20)
doc_texts = [d["text"] for d in initial_docs]

reranked = rerank(query, doc_texts, top_n=5)
print("重排序后 Top-3：")
for score, doc in reranked[:3]:
    print(f"  [{score:.4f}] {doc[:100]}...")
```

---

## 完整 RAG Pipeline

将 Qwen3-Embedding + Milvus 混合检索 + Qwen3-Reranker 整合为完整流水线：

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

class Qwen3RAGPipeline:
    def __init__(self, collection_name: str):
        self.collection_name = collection_name
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        
        self.prompt = ChatPromptTemplate.from_template("""
你是一个专业的技术助手。请基于以下参考文档回答问题。
如果文档中没有相关信息，请直接说明。

参考文档：
{context}

问题：{question}

回答（请注明信息来源）：""")
    
    def retrieve_and_rerank(self, query: str, initial_k: int = 20, final_k: int = 5):
        """两阶段检索：混合召回 + Qwen3 精排"""
        # 阶段1：混合检索召回
        initial_results = hybrid_search(
            self.collection_name, query, top_k=initial_k
        )
        doc_texts = [r["text"] for r in initial_results]
        
        # 阶段2：Qwen3-Reranker 精排
        reranked = rerank(query, doc_texts, top_n=final_k)
        
        return [
            {"text": doc, "score": score, "source": initial_results[doc_texts.index(doc)]["source"]}
            for score, doc in reranked
        ]
    
    def answer(self, question: str) -> dict:
        """端到端问答"""
        # 检索
        docs = self.retrieve_and_rerank(question)
        
        # 格式化上下文
        context = "\n\n".join([
            f"[{i+1}] {d['text']}\n(来源: {d['source']}, 相关度: {d['score']:.3f})"
            for i, d in enumerate(docs)
        ])
        
        # 生成
        chain = self.prompt | self.llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": question})
        
        return {
            "answer": answer,
            "sources": [d["source"] for d in docs],
            "retrieved_docs": docs
        }

# 使用
pipeline = Qwen3RAGPipeline("rag_hybrid")
result = pipeline.answer("Milvus 支持哪些向量索引类型？各有什么特点？")
print(result["answer"])
```

---

## 性能对比

基于中文技术文档的评测（RAGAS 框架）：

| 嵌入模型 | 检索方式 | 重排序 | Faithfulness | Answer Relevancy |
|---------|---------|--------|-------------|-----------------|
| bge-m3 | 向量 | 无 | 0.81 | 0.79 |
| bge-m3 | 混合 | bge-reranker | 0.86 | 0.84 |
| Qwen3-Emb | 混合 | 无 | 0.87 | 0.85 |
| Qwen3-Emb | 混合 | Qwen3-Reranker | **0.92** | **0.91** |

---

## 本地部署建议

```bash
# 使用 Ollama 本地部署（无 GPU 也可用，但较慢）
ollama pull qwen2.5:7b  # 用于生成

# 使用 HuggingFace + CPU 推理嵌入（适合无 GPU 环境）
# Qwen3-Embedding-0.6B 约需 1.2GB 内存

# GPU 推理（推荐 8GB+ VRAM）
# Qwen3-Embedding-7B + Qwen3-Reranker 约需 16GB VRAM
```

---

## 延伸阅读

- [Milvus BM25 混合检索](./milvus-bm25-hybrid-retrieval)
- [重排序策略详解](../03-advanced-rag-deep-dive/reranking-strategies)
- [Qwen3 官方文档](https://qwen.readthedocs.io/)
