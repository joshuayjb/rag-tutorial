---
id: 02-pipeline-deep-dive
title: 生产级 RAG 流水线深度解析
sidebar_label: 流水线深度解析
sidebar_position: 3
---

# 生产级 RAG 流水线深度解析

> 本文拆解生产环境中 RAG 系统的完整管道，分析每个阶段的设计决策与工程考量。

## 整体架构

```
┌──────────────── 离线管道 ────────────────────┐
│                                              │
│  文档源 → 解析 → 清洗 → 分块 → 向量化 → 存储  │
│                                              │
└──────────────────────────────────────────────┘

┌──────────────── 在线管道 ────────────────────┐
│                                              │
│  用户查询 → 预处理 → 检索 → 后处理 → 生成    │
│                ↑              ↑              │
│           查询改写         重排序/压缩        │
└──────────────────────────────────────────────┘

┌──────────────── 监控与评估 ──────────────────┐
│  延迟 | 质量分数 | 检索命中率 | 用户反馈      │
└──────────────────────────────────────────────┘
```

---

## 离线管道：文档处理

### 阶段1：文档解析

**挑战分级：**

| 文档类型 | 解析难度 | 推荐工具 |
|---------|---------|---------|
| 纯文本/Markdown | ⭐ | 直接读取 |
| Word/DOCX | ⭐⭐ | python-docx |
| 结构良好 PDF | ⭐⭐⭐ | PyMuPDF |
| 扫描版 PDF | ⭐⭐⭐⭐ | PaddleOCR + PyMuPDF |
| 含表格 PDF | ⭐⭐⭐⭐ | Camelot/Unstructured |
| PPT/Excel | ⭐⭐⭐ | python-pptx/openpyxl |

**生产级文档解析器：**

```python
from unstructured.partition.auto import partition
from unstructured.cleaners.core import clean_extra_whitespace

def robust_document_parser(file_path: str) -> list[str]:
    """生产级多格式文档解析器"""
    try:
        # Unstructured 自动识别格式并解析
        elements = partition(filename=file_path)
        
        # 按元素类型处理
        processed = []
        for element in elements:
            text = str(element)
            # 清洗
            text = clean_extra_whitespace(text)
            if len(text.strip()) > 20:  # 过滤过短内容
                processed.append(text)
        
        return processed
    except Exception as e:
        print(f"解析失败 {file_path}: {e}")
        return []
```

### 阶段2：文本清洗

```python
import re

def clean_text(text: str) -> str:
    """标准化文本清洗流程"""
    # 1. 去除多余空白
    text = re.sub(r'\s+', ' ', text).strip()
    
    # 2. 去除特殊控制字符
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    
    # 3. 统一引号/破折号
    text = text.replace('\u201c', '"').replace('\u201d', '"')
    text = text.replace('\u2018', "'").replace('\u2019', "'")
    text = text.replace('\u2014', '--').replace('\u2013', '-')
    
    # 4. 去除页眉页脚（常见模式）
    lines = text.split('\n')
    lines = [l for l in lines if not re.match(r'^第\s*\d+\s*页|Page \d+', l)]
    
    return '\n'.join(lines)
```

### 阶段3：智能分块

```python
class SmartChunker:
    """根据内容类型自适应分块"""
    
    def chunk(self, text: str, source: str) -> list[str]:
        ext = source.rsplit('.', 1)[-1].lower()
        
        if ext in ['md', 'rst']:
            return self._markdown_chunk(text)
        elif ext in ['py', 'js', 'ts', 'java']:
            return self._code_chunk(text)
        else:
            return self._semantic_chunk(text)
    
    def _markdown_chunk(self, text: str) -> list[str]:
        """按 Markdown 标题层级分块"""
        sections = re.split(r'\n(?=#{1,3} )', text)
        chunks = []
        for section in sections:
            if len(section) > 2000:
                # 超长节再次切分
                chunks.extend(self._fixed_chunk(section, 1000, 100))
            elif len(section) > 50:
                chunks.append(section)
        return chunks
    
    def _code_chunk(self, code: str) -> list[str]:
        """按函数/类边界分块"""
        # 按空行分隔代码块
        blocks = re.split(r'\n{2,}', code)
        return [b for b in blocks if len(b.strip()) > 30]
    
    def _fixed_chunk(self, text: str, size: int = 512, overlap: int = 50) -> list[str]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=size, chunk_overlap=overlap
        )
        return splitter.split_text(text)
    
    def _semantic_chunk(self, text: str) -> list[str]:
        """语义分块（基于相似度）"""
        from langchain_experimental.text_splitter import SemanticChunker
        splitter = SemanticChunker(embeddings_model)
        return splitter.split_text(text)
```

---

## 在线管道：查询到答案

### 阶段1：查询预处理

```python
class QueryPreprocessor:
    def process(self, query: str) -> dict:
        return {
            "original": query,
            "rewritten": self._rewrite(query),
            "language": self._detect_lang(query),
            "intent": self._classify_intent(query),
        }
    
    def _detect_lang(self, text: str) -> str:
        chinese_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
        return "zh" if chinese_chars / max(len(text), 1) > 0.3 else "en"
    
    def _classify_intent(self, query: str) -> str:
        """简单意图分类（可换成 LLM 实现）"""
        if any(kw in query for kw in ["怎么", "如何", "步骤", "方法"]):
            return "how_to"
        elif any(kw in query for kw in ["区别", "对比", "vs", "比较"]):
            return "comparison"
        elif any(kw in query for kw in ["是什么", "定义", "概念"]):
            return "definition"
        return "general"
```

### 阶段2：检索层

```python
class ProductionRetriever:
    """生产级检索器：混合检索 + 自适应 Top-K"""
    
    def __init__(self, vectorstore, documents):
        self.vector_retriever = vectorstore.as_retriever(search_kwargs={"k": 20})
        self.bm25_retriever = BM25Retriever.from_documents(documents, k=20)
        self.reranker = CrossEncoderReranker(
            model=HuggingFaceCrossEncoder("BAAI/bge-reranker-v2-m3"),
            top_n=5
        )
    
    def retrieve(self, query: str, intent: str = "general") -> list:
        # 根据意图调整权重
        weights = {"how_to": [0.3, 0.7], "comparison": [0.5, 0.5]}.get(intent, [0.4, 0.6])
        
        ensemble = EnsembleRetriever(
            retrievers=[self.bm25_retriever, self.vector_retriever],
            weights=weights
        )
        
        initial_docs = ensemble.invoke(query)
        
        # 重排序
        reranker_retriever = ContextualCompressionRetriever(
            base_compressor=self.reranker,
            base_retriever=ensemble
        )
        return reranker_retriever.invoke(query)
```

### 阶段3：生成层

```python
class ProductionGenerator:
    """生产级生成器：带幻觉检测和来源引用"""
    
    PROMPT = ChatPromptTemplate.from_template("""
你是一个专业助手。请严格基于以下参考资料回答问题。

参考资料：
{context}

问题：{question}

要求：
1. 只使用参考资料中的信息，不要编造
2. 在回答中用 [来源N] 标注信息出处
3. 如果资料不足以回答，请明确说明

回答：""")
    
    def generate(self, question: str, docs: list) -> dict:
        context_parts = []
        for i, doc in enumerate(docs):
            source = doc.metadata.get("source", f"文档{i+1}")
            context_parts.append(f"[来源{i+1}] ({source})\n{doc.page_content}")
        context = "\n\n".join(context_parts)
        
        chain = self.PROMPT | llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": question})
        
        # 幻觉检测
        faithfulness_score = self._check_faithfulness(answer, context)
        
        return {
            "answer": answer,
            "faithfulness": faithfulness_score,
            "sources": [doc.metadata.get("source") for doc in docs],
        }
    
    def _check_faithfulness(self, answer: str, context: str) -> float:
        """简单幻觉检测：检查答案中的关键句是否能在上下文中找到支撑"""
        check_prompt = f"""判断以下答案是否完全基于给定上下文，没有编造内容。

上下文：{context[:2000]}

答案：{answer}

评分（0-1，1表示完全忠实）："""
        result = llm.invoke(check_prompt).content
        try:
            return float(re.search(r'0\.\d+|[01]', result).group())
        except:
            return 0.5
```

---

## 生产部署考量

### 性能优化

```python
# 1. 向量化缓存（避免重复计算）
from functools import lru_cache
import hashlib

@lru_cache(maxsize=1000)
def cached_embed(text: str) -> list:
    return embeddings_model.embed_query(text)

# 2. 异步处理
import asyncio

async def async_retrieve(query: str, retriever) -> list:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, retriever.invoke, query)

# 3. 批量向量化
def batch_embed(texts: list, batch_size: int = 32) -> list:
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        all_embeddings.extend(embeddings_model.embed_documents(batch))
    return all_embeddings
```

### 监控指标

```python
import time
from dataclasses import dataclass

@dataclass
class RAGMetrics:
    query: str
    retrieval_latency_ms: float
    generation_latency_ms: float
    num_retrieved_docs: int
    faithfulness_score: float
    answer_relevancy_score: float

def monitored_rag_query(question: str, pipeline) -> dict:
    """带监控的 RAG 查询"""
    t0 = time.time()
    
    docs = pipeline.retriever.invoke(question)
    retrieval_ms = (time.time() - t0) * 1000
    
    t1 = time.time()
    result = pipeline.generator.generate(question, docs)
    generation_ms = (time.time() - t1) * 1000
    
    metrics = RAGMetrics(
        query=question,
        retrieval_latency_ms=retrieval_ms,
        generation_latency_ms=generation_ms,
        num_retrieved_docs=len(docs),
        faithfulness_score=result["faithfulness"],
        answer_relevancy_score=0.0  # 需额外计算
    )
    
    # 记录到监控系统（Prometheus/DataDog 等）
    log_metrics(metrics)
    
    return result
```

---

## 延伸阅读

- [数据处理与索引](./03-data-processing-indexing)
- [核心项目源码分析](./04-key-projects-analysis)
