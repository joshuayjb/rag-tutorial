---
id: graph-rag
title: Graph RAG
sidebar_label: Graph RAG
sidebar_position: 13
---

# Graph RAG

> Graph RAG 是微软研究院提出的革命性方法，将文档知识库转化为知识图谱，实现对"全局性"问题的强大回答能力。

## 传统 RAG 的全局性问题盲区

传统 RAG 擅长局部事实检索，但无法回答需要综合整体文档集的问题：

```
❌ 传统 RAG 难以回答：
  "这批文档的主要主题是什么？"
  "文档中提到的所有公司之间有什么关联？"
  "整体来看，这些研究的主要结论是什么？"

✅ Graph RAG 可以回答：
  通过知识图谱的社区摘要，能从全局视角回答
```

---

## Graph RAG 核心流程

### 阶段一：知识图谱构建（离线）

```
原始文档
    ↓
1. 实体抽取：识别文档中的命名实体（人、地、机构、概念）
    ↓
2. 关系抽取：识别实体间的关系（A 属于 B，X 合作了 Y）
    ↓
3. 图构建：以实体为节点，关系为边，构建知识图谱
    ↓
4. 社区检测：Leiden 算法找出图中紧密相连的实体群组
    ↓
5. 分层摘要：为每个社区生成不同粒度的摘要
```

### 阶段二：检索与生成（在线）

```
用户查询
    ↓
判断查询类型：
  ├── 全局查询 → 社区摘要检索（Map-Reduce 汇总）
  └── 局部查询 → 实体级向量检索 + 图遍历
    ↓
生成答案
```

---

## 实现（使用 graphrag 库）

### 安装与初始化

```bash
pip install graphrag
mkdir -p ./rag_docs/input
# 将文档放入 input 目录

python -m graphrag.index --init --root ./rag_docs
```

### 配置文件（settings.yml）

```yaml
encoding_model: cl100k_base
skip_workflows: []
llm:
  api_key: ${GRAPHRAG_API_KEY}
  model: gpt-4o-mini
  model_supports_json: true

embeddings:
  llm:
    api_key: ${GRAPHRAG_API_KEY}
    model: text-embedding-3-small

chunks:
  size: 1200
  overlap: 100

entity_extraction:
  max_gleanings: 1

community_reports:
  max_length: 2000
  max_input_length: 8000
```

### 执行索引

```bash
python -m graphrag.index --root ./rag_docs
# 这个过程会调用大量 LLM，费用较高
# 对于 100 个文档，预计消耗 5-20 美元
```

### 查询

```python
# 全局查询（适合宏观问题）
result = graphrag.query.GlobalSearch(
    config=config,
    root_dir="./rag_docs"
).search("这批文档的核心主题是什么？")

# 局部查询（适合具体事实）
result = graphrag.query.LocalSearch(
    config=config,
    root_dir="./rag_docs"  
).search("RAG 和微调的主要区别是什么？")
```

---

## 手动构建轻量版 Graph RAG

不依赖完整 graphrag 库，手动实现核心逻辑：

```python
import networkx as nx
from collections import defaultdict

# 步骤1：实体关系抽取
extract_prompt = """从以下文本中提取所有实体和它们之间的关系。

格式：
ENTITY: [实体名] | [实体类型]
RELATIONSHIP: [实体A] | [关系] | [实体B]

文本：{text}"""

def extract_graph(text):
    result = llm.invoke(extract_prompt.format(text=text))
    # 解析结果，构建图
    entities, relationships = parse_extraction(result.content)
    return entities, relationships

# 步骤2：构建知识图谱
G = nx.Graph()
for doc in documents:
    entities, relationships = extract_graph(doc.page_content)
    for entity in entities:
        G.add_node(entity["name"], type=entity["type"])
    for rel in relationships:
        G.add_edge(rel["source"], rel["target"], relation=rel["relation"])

# 步骤3：社区检测
from community import community_louvain
partition = community_louvain.best_partition(G)

# 步骤4：为每个社区生成摘要
communities = defaultdict(list)
for node, community_id in partition.items():
    communities[community_id].append(node)

community_summaries = {}
for cid, nodes in communities.items():
    subgraph = G.subgraph(nodes)
    # 生成该社区的摘要
    summary = summarize_community(subgraph, documents)
    community_summaries[cid] = summary

# 步骤5：全局查询
def global_search(query, community_summaries):
    # Map：并行对每个社区摘要生成局部答案
    partial_answers = []
    for cid, summary in community_summaries.items():
        answer = rag_chain.invoke({"context": summary, "question": query})
        partial_answers.append(answer)
    
    # Reduce：汇总所有局部答案
    final_answer = synthesize(query, partial_answers)
    return final_answer
```

---

## Graph RAG vs 传统 RAG

| 维度 | 传统 RAG | Graph RAG |
|------|---------|----------|
| 局部事实查询 | ✅ 优秀 | ✅ 良好 |
| 全局综合查询 | ❌ 弱 | ✅ 优秀 |
| 多跳关系推理 | ⚠️ 有限 | ✅ 强 |
| 构建成本 | 低 | 高（大量 LLM 调用） |
| 查询速度 | 快 | 慢（全局查询需 Map-Reduce）|
| 适合场景 | 精确问答 | 分析、综合、探索性问答 |

---

## 什么时候用 Graph RAG？

✅ **适合：**
- 大量相互关联的文档（学术论文集、新闻档案）
- 需要回答"全局性"分析问题
- 关系型知识密集（人物关系、组织架构）

❌ **不适合：**
- 文档间关联性弱
- 只需要简单事实查询
- 成本敏感场景（Graph RAG 索引构建费用较高）

---

## 参考资源

- 论文：[From Local to Global: A Graph RAG Approach](https://arxiv.org/abs/2404.16130)（Microsoft Research, 2024）
- 开源库：[microsoft/graphrag](https://github.com/microsoft/graphrag)
- 轻量替代：[nano-graphrag](https://github.com/gusye1234/nano-graphrag)
