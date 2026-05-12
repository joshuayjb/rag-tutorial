---
id: 03-data-processing-indexing
title: 数据处理与索引最佳实践
sidebar_label: 数据处理与索引
sidebar_position: 4
---

# 数据处理与索引最佳实践

> 本文总结企业级 RAG 系统在数据处理和索引构建阶段的最佳实践，这是决定 RAG 最终质量的基础。

## 核心原则

:::tip 黄金法则
**垃圾进，垃圾出（Garbage In, Garbage Out）**

RAG 系统的上限由知识库质量决定，而非模型质量。投资于数据质量的回报往往远大于更换更昂贵的模型。
:::

---

## 数据质量检查清单

### 文档级别

```python
def document_quality_check(doc_content: str) -> dict:
    """文档质量评估"""
    issues = []
    
    # 1. 长度检查
    if len(doc_content) < 100:
        issues.append("文档过短，可能无实质内容")
    
    # 2. 噪音检查
    non_chinese_ratio = len(re.findall(r'[^\u4e00-\u9fff\w\s]', doc_content)) / max(len(doc_content), 1)
    if non_chinese_ratio > 0.3:
        issues.append(f"特殊字符比例过高: {non_chinese_ratio:.1%}")
    
    # 3. 重复内容检查
    lines = doc_content.split('\n')
    unique_lines = set(lines)
    if len(unique_lines) / max(len(lines), 1) < 0.7:
        issues.append("存在大量重复行")
    
    # 4. 编码问题
    if '?' * 3 in doc_content or '□' * 3 in doc_content:
        issues.append("可能存在乱码")
    
    return {
        "score": max(0, 1 - len(issues) * 0.2),
        "issues": issues,
        "word_count": len(doc_content),
    }

# 批量检查
def batch_quality_check(documents: list) -> list:
    results = []
    for doc in documents:
        check = document_quality_check(doc.page_content)
        if check["score"] < 0.6:
            print(f"⚠️  低质量文档: {doc.metadata.get('source')} - {check['issues']}")
        results.append(check)
    
    avg_score = sum(r["score"] for r in results) / len(results)
    print(f"\n知识库整体质量分: {avg_score:.2f}")
    return results
```

---

## 元数据设计

丰富的元数据是实现精准过滤检索的前提：

```python
from datetime import datetime
import hashlib

def enrich_metadata(doc, source_file: str) -> dict:
    """为文档添加丰富元数据"""
    content = doc.page_content
    
    return {
        # 来源信息
        "source": source_file,
        "file_type": source_file.rsplit('.', 1)[-1].lower(),
        
        # 时间信息
        "indexed_at": datetime.now().isoformat(),
        "created_at": get_file_creation_time(source_file),
        
        # 内容信息
        "content_hash": hashlib.md5(content.encode()).hexdigest(),
        "word_count": len(content),
        "language": detect_language(content),
        
        # 分类信息（可手动标注或 LLM 自动分类）
        "category": auto_classify(content),
        "tags": extract_keywords(content),
        
        # 质量分数
        "quality_score": document_quality_check(content)["score"],
    }

def auto_classify(content: str) -> str:
    """LLM 自动分类"""
    prompt = f"""请将以下内容分类为以下类别之一：
tutorial / api-doc / paper / blog / faq / code / other

内容（前500字）：{content[:500]}

类别（只输出类别名）："""
    return llm.invoke(prompt).content.strip().lower()
```

---

## 增量更新策略

生产系统必须支持知识库的增量更新：

```python
class IncrementalIndexer:
    """增量更新索引管理器"""
    
    def __init__(self, vectorstore, index_registry_path: str = "index_registry.json"):
        self.vectorstore = vectorstore
        self.registry_path = index_registry_path
        self.registry = self._load_registry()
    
    def _load_registry(self) -> dict:
        """加载已索引文件的记录（文件路径 → 内容哈希）"""
        if os.path.exists(self.registry_path):
            with open(self.registry_path) as f:
                return json.load(f)
        return {}
    
    def _save_registry(self):
        with open(self.registry_path, 'w') as f:
            json.dump(self.registry, f, ensure_ascii=False, indent=2)
    
    def update(self, document_dir: str):
        """扫描目录，仅处理新增/变更的文件"""
        files = list(Path(document_dir).rglob("*.md")) + \
                list(Path(document_dir).rglob("*.pdf")) + \
                list(Path(document_dir).rglob("*.txt"))
        
        added, updated, skipped = 0, 0, 0
        
        for file_path in files:
            file_str = str(file_path)
            current_hash = self._file_hash(file_path)
            
            if file_str not in self.registry:
                # 新文件：直接索引
                self._index_file(file_path)
                self.registry[file_str] = current_hash
                added += 1
            elif self.registry[file_str] != current_hash:
                # 文件变更：删除旧索引，重新索引
                self._delete_file_docs(file_str)
                self._index_file(file_path)
                self.registry[file_str] = current_hash
                updated += 1
            else:
                skipped += 1
        
        self._save_registry()
        print(f"增量更新完成: 新增 {added}，更新 {updated}，跳过 {skipped}")
    
    def _file_hash(self, file_path) -> str:
        with open(file_path, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()
    
    def _index_file(self, file_path):
        """加载、解析、分块、向量化并存储"""
        loader = TextLoader(str(file_path), encoding='utf-8')
        docs = loader.load()
        chunks = splitter.split_documents(docs)
        for chunk in chunks:
            chunk.metadata.update(enrich_metadata(chunk, str(file_path)))
        self.vectorstore.add_documents(chunks)
    
    def _delete_file_docs(self, file_str: str):
        """删除指定文件的所有文档"""
        # 不同向量库实现不同，以 Chroma 为例
        self.vectorstore._collection.delete(
            where={"source": file_str}
        )
```

---

## 知识库分区管理

企业级系统通常需要多租户或多部门隔离：

```python
class MultiTenantVectorStore:
    """多租户向量库管理"""
    
    def __init__(self, base_client):
        self.client = base_client
        self.collections = {}
    
    def get_or_create_tenant_store(self, tenant_id: str):
        """获取或创建租户专属向量库"""
        collection_name = f"tenant_{tenant_id}"
        if collection_name not in self.collections:
            self.collections[collection_name] = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"tenant_id": tenant_id}
            )
        return self.collections[collection_name]
    
    def retrieve_for_tenant(self, tenant_id: str, query: str, k: int = 5) -> list:
        store = self.get_or_create_tenant_store(tenant_id)
        results = store.query(query_texts=[query], n_results=k)
        return results
```

---

## 性能优化要点

```
索引阶段性能优化：

1. 批量向量化（batch_size=32-128）
   → 比逐条处理快 10-20 倍

2. 并行文档处理（多进程/多线程）
   → 文档解析是 CPU 密集型，可并行

3. GPU 加速向量化
   → 使用本地 GPU 模型，速度提升 5-10 倍

4. 增量更新
   → 避免全量重建，节省大量时间

5. 压缩存储
   → 使用 PQ 量化，降低内存占用 8-32 倍
```

---

## 延伸阅读

- [核心项目分析](./04-key-projects-analysis)
- [混合检索实战](../04-advanced-rag-practice/milvus-bm25-hybrid-retrieval)
