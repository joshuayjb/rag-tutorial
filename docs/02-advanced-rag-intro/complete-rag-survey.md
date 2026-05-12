---
id: complete-rag-survey
title: RAG 完整综述
sidebar_label: RAG 完整综述
sidebar_position: 4
---

# RAG 完整综述

> 本文对 RAG（检索增强生成）技术进行全面系统的梳理，覆盖技术分类、核心模块、评估体系与前沿进展。

## RAG 技术全景图

```
┌─────────────────────────────────────────────────────────┐
│                    RAG 技术体系                           │
├─────────────┬─────────────────┬─────────────────────────┤
│  Naive RAG  │  Advanced RAG   │      Modular RAG         │
├─────────────┴─────────────────┴─────────────────────────┤
│                 核心技术模块                               │
│  索引 │ 检索 │ 生成 │ 评估 │ 增强策略                      │
└─────────────────────────────────────────────────────────┘
```

---

## 一、索引技术（Indexing）

### 1.1 分块策略

**Token-based Chunking**
- 按 token 数切割，配合重叠窗口
- 简单高效，适合均质文本

**Sentence-based Chunking**
- 以句子为最小单位
- 保留句子完整性，但大小不一致

**Semantic Chunking**
- 基于语义相似度动态决定边界
- 效果好，但计算成本高

**Document-structure-based Chunking**
- 利用 Markdown/HTML 结构切分
- 最大化保留文档逻辑结构

### 1.2 索引增强

**摘要索引（Summary Index）**
- 为每块文档生成摘要
- 用摘要向量做检索，返回原文

**假设问题索引（Hypothetical Questions Index）**
- 为每块文档生成可能被问到的问题
- 用问题向量检索，拉近查询与文档的语义距离

**知识图谱索引（Knowledge Graph Index）**
- 提取实体与关系，构建图结构
- 支持多跳推理查询

---

## 二、检索技术（Retrieval）

### 2.1 检索粒度

| 粒度 | 说明 | 适用场景 |
|------|------|---------|
| Token 级 | 极细粒度，计算量大 | 罕见 |
| 句子级 | 精准，上下文有限 | 短文本 QA |
| 段落级 | 均衡，最常用 | 通用场景 |
| 文档级 | 召回率高，噪音多 | 粗粒度初筛 |
| 知识图谱 | 支持推理 | 复杂关系查询 |

### 2.2 检索算法

**精确最近邻（Exact NN）**
- 暴力搜索，精度 100%
- 适合小规模（< 10万条）

**近似最近邻（ANN）**
- HNSW、IVF、PQ 等算法
- 在精度和速度之间取平衡
- 大规模场景必选

**倒排索引（BM25/TF-IDF）**
- 关键词匹配，速度极快
- 无语义理解，对同义词不友好

### 2.3 多路检索融合

**RRF（Reciprocal Rank Fusion）**

```
RRF_score(d) = Σ  1 / (k + r(d))
```

其中 `r(d)` 是文档 `d` 在检索结果 `R` 中的排名，`k=60` 为平滑系数。

**加权融合**

```python
final_score = alpha * dense_score + (1 - alpha) * sparse_score
```

---

## 三、增强策略（Augmentation）

### 3.1 预检索增强

| 技术 | 原理 | 效果 |
|------|------|------|
| 查询改写 | LLM 将口语化查询改写为更规范的形式 | ★★★★ |
| 查询分解 | 将复杂查询分解为多个子查询 | ★★★★★ |
| HyDE | 生成假设性答案，用答案检索 | ★★★★ |
| Step-Back Prompting | 先提炼更抽象的问题，再检索 | ★★★ |
| Query2Doc | 生成伪文档扩展查询 | ★★★ |

### 3.2 后检索增强

| 技术 | 原理 | 效果 |
|------|------|------|
| Reranking | Cross-Encoder 精排 | ★★★★★ |
| 上下文压缩 | 提取最相关句子 | ★★★★ |
| 结果去重 | MMR 最大边际相关性 | ★★★ |
| 来源权重 | 根据来源可信度加权 | ★★★ |

### 3.3 迭代增强

**Multi-hop Retrieval（多跳检索）**

```
Query → 第一轮检索 → 基于结果生成子查询 → 第二轮检索 → ... → 最终生成
```

**Self-Ask**
- 模型先生成需要回答的子问题
- 逐一检索解答子问题
- 综合得出最终答案

**ReAct（推理 + 行动）**
- 交替进行"思考"和"检索行动"
- 每步检索结果指导下一步

---

## 四、生成技术（Generation）

### 4.1 上下文利用策略

**Stuffing（填充）**
- 将所有检索结果直接塞入提示词
- 简单，但受限于上下文窗口

**Map-Reduce**
- 分别处理每个文档块，再汇总
- 适合长文档摘要

**Refine（精炼）**
- 顺序处理文档，逐步细化答案
- 保留更多细节，但耗时

**Map-Rerank**
- 分别对每块生成答案并打分
- 返回得分最高的答案

### 4.2 引用与溯源

```python
CITATION_PROMPT = """
请根据以下参考资料回答问题，并在答案中标注来源编号（如 [1]、[2]）。

参考资料：
[1] {source_1_content} （来源：{source_1_title}）
[2] {source_2_content} （来源：{source_2_title}）

问题：{question}
"""
```

---

## 五、评估体系（Evaluation）

### 5.1 端到端评估

| 指标 | 说明 | 工具 |
|------|------|------|
| Exact Match (EM) | 完全精确匹配率 | 手工/自动 |
| F1 Score | token 级重叠 | 手工/自动 |
| ROUGE | 摘要质量 | rouge-score |
| BERTScore | 语义相似度 | bert-score |

### 5.2 分阶段评估（RAGAS 框架）

```
检索质量：
  - Context Precision（上下文精确率）
  - Context Recall（上下文召回率）

生成质量：
  - Faithfulness（忠实度）—— 答案是否基于检索内容
  - Answer Relevancy（答案相关性）—— 答案是否回答了问题
  - Answer Correctness（答案正确性）—— 与参考答案的一致性
```

### 5.3 评估数据集

| 数据集 | 领域 | 规模 | 特点 |
|--------|------|------|------|
| Natural Questions | 开放域 | 307K | Google 真实搜索问题 |
| HotpotQA | 多跳推理 | 113K | 需要多文档推理 |
| TriviaQA | 事实性 | 95K | 人工撰写 |
| MMLU | 多学科 | 14K | 57 个学科 |
| BEIR | 多领域 | 18 个数据集 | 检索基准测试 |

---

## 六、高级 RAG 模式

### 6.1 Self-RAG

模型学会自主决定：
- 是否需要检索？（Retrieve token）
- 检索内容是否相关？（ISREL token）
- 生成内容是否有据可查？（ISSUP token）
- 整体回答质量如何？（ISUSE token）

### 6.2 Corrective RAG（CRAG）

```
检索 → 相关性评分
  ├── 高相关 → 直接使用
  ├── 低相关 → 触发网络搜索
  └── 中等   → 结合使用，关键词细化
```

### 6.3 Graph RAG（微软）

将文档知识库转化为知识图谱：
1. **实体提取**：从文档中提取命名实体
2. **关系构建**：识别实体间的关系
3. **社区检测**：对相关实体聚类
4. **分层摘要**：生成不同粒度的摘要
5. **图增强检索**：结合图结构和向量检索

**优势**：支持全局性问题（如"这批文档的主要主题是什么？"）

### 6.4 HippoRAG

受人类记忆机制启发：
- 利用知识图谱模拟人脑海马体的记忆整合
- 通过 Personalized PageRank 在图上传播相关性
- 对多跳推理和知识整合任务效果显著

---

## 七、工程化挑战

### 7.1 性能优化

| 瓶颈 | 优化策略 |
|------|---------|
| 向量化延迟 | 批量离线处理，GPU 加速 |
| 检索延迟 | ANN 算法，缓存热点查询 |
| LLM 延迟 | 流式输出，异步处理 |
| 内存占用 | 量化压缩嵌入向量 |

### 7.2 知识库维护

- **版本管理**：追踪文档更新历史
- **去重策略**：避免重复文档影响检索结果
- **冷热分层**：高频访问文档缓存，低频归档
- **权限控制**：多租户隔离，细粒度访问控制

### 7.3 可观测性

- 记录每次检索的查询、结果、相关性分数
- 追踪生成质量指标（Faithfulness、Relevancy）
- 建立异常告警机制

---

## 八、2025-2026 前沿进展

> 本节整理 2025 年以来 RAG 领域最重要的技术突破与新兴方法。

### 8.1 HippoRAG v2（记忆强化 RAG）

**核心思想**：模拟人脑海马体（Hippocampus）的记忆整合机制

```
文档语料
   ↓
[知识图谱构建] ← 实体提取 + 关系识别
   ↓
[Personalized PageRank] ← 从查询实体出发，在图上传播相关性
   ↓
[段落密集检索] ← 与图检索结果融合
   ↓
精准的多跳推理结果
```

**性能亮点**（ICML 2025）：
- 事实记忆（Factual Memory）：比标准 RAG 提升 15-20%
- 关联记忆（Associative Memory）：多跳推理场景大幅领先
- 实现非参数化持续学习，无需重新训练模型即可获取新知识

---

### 8.2 LightRAG（双层图增强检索）

针对 GraphRAG 计算成本过高的问题，LightRAG 提出更轻量的方案：

| 层级 | 检索对象 | 适用查询类型 |
|------|---------|------------|
| 实体层（Entity） | 知识图谱中的具体实体节点 | 精确事实查询 |
| 主题层（Topic） | 社区摘要与主题聚合 | 全局性/宏观查询 |

**优势**：构建成本比 GraphRAG 降低 60%+，检索延迟更低

---

### 8.3 RAG 2.0（端到端联合优化）

传统 RAG 检索器与生成器分别优化，存在语义失配问题：

```
传统 RAG：检索器（独立训练）→ 生成器（独立训练）→ 串联推理
           ↑ 可能存在目标不一致的问题

RAG 2.0：检索器 ←──反向传播──→ 生成器
          └──────────────────────────────┘
               端到端以最终答案质量为目标联合优化
```

**关键技术**：
- 可微分检索（Differentiable Retrieval）
- 检索器梯度近似计算
- 直接偏好优化（DPO）与检索策略结合

---

### 8.4 多模态 RAG（Multimodal RAG）

**技术路径对比**：

| 路径 | 原理 | 优点 | 缺点 |
|------|------|------|------|
| 模态转换（Text-centric） | OCR/VLM 将图像转文本再检索 | 工程简单，兼容现有系统 | 图像信息损失大 |
| 原生多模态（Late Interaction） | 统一多模态编码器 + 张量索引 | 保留原始模态信息 | 存储与计算压力大 |

**工程优化方向**（2025）：
- 张量量化压缩（如 1-bit ColPali 量化）
- 自适应 Token 剪枝，降低多模态检索延迟
- 视频 RAG（VideoRAG）：按帧/场景构建时序索引

---

### 8.5 DeepRAG（决策过程建模）

将 RAG 的检索决策建模为**马尔可夫决策过程（MDP）**：

```
状态（State）：当前推理上下文
动作（Action）：检索 or 直接推理
奖励（Reward）：最终答案质量

训练目标：学习最优检索策略，减少不必要的检索调用
```

**效果**：在复杂推理任务上，以更少的检索次数达到更高的准确率

---

### 8.6 Late Chunking（晚期分块）

解决传统分块「全局上下文丢失」的问题：

```
传统分块流程：
  文档 → 切块① 切块② 切块③ → 各块独立嵌入
  问题：每块嵌入时看不到其他块的内容

Late Chunking：
  文档 → 长上下文模型生成 token 级嵌入序列
       → 按结构边界聚合 token 嵌入 → 块嵌入
  优势：每个块的嵌入包含完整文档的上下文信息
```

---

### 8.7 上下文工程（Context Engineering）

2025 年新兴工程领域，核心关注如何高效组装上下文：

```
检索阶段        →     上下文组装阶段      →    推理阶段
─────────────────────────────────────────────────────
向量检索         │  排序与优先级           │  长上下文利用
图检索           │  去重与压缩             │  中间位置偏见处理
BM25 检索        │  结构化拼接             │  引用追踪
工具调用结果     │  记忆注入               │  流式生成
```

**最佳实践**：
- 重要内容放在上下文**开头或结尾**（避免中间迷失效应）
- 检索结果数量 > 质量，宁可精简也不要堆砌
- 记忆（Memory）+ 知识库（Knowledge）+ 工具（Tools）协同注入

---

## 九、未来研究方向（2025-2026）

| 方向 | 当前进展 | 挑战 |
|------|---------|------|
| 长上下文 vs RAG 协同 | 长窗口模型（1M tokens）与 RAG 互补使用 | 成本与延迟权衡 |
| 多模态统一检索 | Late Interaction + 张量索引 | 存储压力，量化损失 |
| RAG + 记忆系统 | MemGPT、HippoRAG v2 等框架 | 记忆衰减与一致性 |
| 联邦 RAG | 隐私保护分布式检索 | 跨域知识融合 |
| RAG 评估标准化 | RAGAS、ARES 等框架 | 多语言、多模态评估 |
| MCP 协议集成 | 标准化工具与知识库接入 | 生态碎片化 |

---

## 参考论文

- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*. NeurIPS.
- Gao et al. (2023). *Retrieval-Augmented Generation for Large Language Models: A Survey*. arXiv.
- Asai et al. (2023). *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*. ICLR 2024.
- Shi et al. (2024). *CRAG: Corrective Retrieval Augmented Generation*. arXiv.
- Edge et al. (2024). *From Local to Global: A Graph RAG Approach to Query-Focused Summarization*. Microsoft Research.
- Gutierrez et al. (2025). *HippoRAG 2: From RAG to Memory*. ICML 2025.
- Edge et al. (2024-2025). *LightRAG: Simple and Fast Retrieval-Augmented Generation*. arXiv.
- RAGFlow Team (2025). *From RAG to Context: A 2025 Year-End Review of RAG*. RAGFlow Blog.
- Chen et al. (2025). *DeepRAG: Thinking to Retrieval Step by Step for Large Language Models*. arXiv.
