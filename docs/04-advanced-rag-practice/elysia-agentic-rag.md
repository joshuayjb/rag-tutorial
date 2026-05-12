---
id: elysia-agentic-rag
title: Elysia Agentic RAG 实践
sidebar_label: Elysia Agentic RAG
sidebar_position: 2
---

# Elysia Agentic RAG 实践

> 本文介绍如何使用 TypeScript + Elysia 框架构建一个 Agentic RAG 后端服务，适合 Node.js/Bun 技术栈的开发者。

## 技术栈

| 组件 | 技术选择 |
|------|---------|
| 运行时 | Bun |
| Web 框架 | Elysia |
| LLM 客户端 | @ai-sdk/openai |
| 向量数据库 | Qdrant |
| 文档处理 | LangChain.js |

---

## 项目结构

```
elysia-rag/
├── src/
│   ├── index.ts          # 服务入口
│   ├── rag/
│   │   ├── retriever.ts  # 检索逻辑
│   │   ├── agent.ts      # Agent 逻辑
│   │   └── tools.ts      # 工具定义
│   ├── indexing/
│   │   ├── loader.ts     # 文档加载
│   │   └── embedder.ts   # 向量化
│   └── config.ts         # 配置
├── package.json
└── bun.lockb
```

---

## 核心实现

### 1. 服务入口（index.ts）

```typescript
import { Elysia } from "elysia";
import { createRAGAgent } from "./rag/agent";

const app = new Elysia()
  .post("/chat", async ({ body }: { body: { question: string; sessionId?: string } }) => {
    const agent = createRAGAgent();
    const result = await agent.invoke({
      question: body.question,
      chatHistory: [],
    });
    return { answer: result.output, sources: result.sources };
  })
  .post("/index", async ({ body }: { body: { documents: string[] } }) => {
    await indexDocuments(body.documents);
    return { success: true, count: body.documents.length };
  })
  .listen(3000);

console.log(`RAG 服务运行在 http://localhost:${app.server?.port}`);
```

### 2. 检索器（retriever.ts）

```typescript
import { QdrantClient } from "@qdrant/js-client-rest";
import { OpenAIEmbeddings } from "@langchain/openai";

const client = new QdrantClient({ url: "http://localhost:6333" });
const embeddings = new OpenAIEmbeddings({
  modelName: "text-embedding-3-small",
});

export async function retrieve(query: string, k = 5) {
  const queryVector = await embeddings.embedQuery(query);
  
  const results = await client.search("documents", {
    vector: queryVector,
    limit: k,
    with_payload: true,
  });
  
  return results.map((r) => ({
    content: r.payload?.content as string,
    source: r.payload?.source as string,
    score: r.score,
  }));
}
```

### 3. Agent 工具定义（tools.ts）

```typescript
import { DynamicTool } from "@langchain/core/tools";
import { retrieve } from "./retriever";

export const knowledgeBaseTool = new DynamicTool({
  name: "knowledge_base_search",
  description: "搜索内部知识库，获取 RAG 技术相关文档。当需要查找特定技术细节时使用。",
  func: async (query: string) => {
    const docs = await retrieve(query, 5);
    if (docs.length === 0) return "知识库中未找到相关文档。";
    return docs
      .map((d, i) => `[${i + 1}] ${d.content}\n来源: ${d.source}`)
      .join("\n\n");
  },
});

export const webSearchTool = new DynamicTool({
  name: "web_search",
  description: "搜索最新的网络信息，当知识库中没有相关内容时使用。",
  func: async (query: string) => {
    // 集成 Tavily 或 Serper API
    const response = await fetch(`https://api.tavily.com/search`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        api_key: process.env.TAVILY_API_KEY,
        query,
        max_results: 3,
      }),
    });
    const data = await response.json();
    return data.results.map((r: any) => r.content).join("\n\n");
  },
});
```

### 4. Agent 核心（agent.ts）

```typescript
import { ChatOpenAI } from "@langchain/openai";
import { AgentExecutor, createOpenAIFunctionsAgent } from "langchain/agents";
import { ChatPromptTemplate, MessagesPlaceholder } from "@langchain/core/prompts";
import { knowledgeBaseTool, webSearchTool } from "./tools";

const SYSTEM_PROMPT = `你是一个专业的 RAG 技术助手。

你可以使用以下工具来回答问题：
- knowledge_base_search: 搜索内部知识库
- web_search: 搜索最新网络信息

工作原则：
1. 优先使用知识库搜索
2. 如果知识库中没有相关信息，再使用网络搜索
3. 回答要准确、简洁，并注明信息来源
4. 如果对答案不确定，请明确说明`;

export function createRAGAgent() {
  const llm = new ChatOpenAI({
    model: "gpt-4o-mini",
    temperature: 0,
  });

  const prompt = ChatPromptTemplate.fromMessages([
    ["system", SYSTEM_PROMPT],
    new MessagesPlaceholder("chat_history"),
    ["human", "{input}"],
    new MessagesPlaceholder("agent_scratchpad"),
  ]);

  const tools = [knowledgeBaseTool, webSearchTool];
  const agent = createOpenAIFunctionsAgent({ llm, tools, prompt });

  return AgentExecutor.fromAgentAndTools({
    agent,
    tools,
    verbose: true,
    maxIterations: 5,
  });
}
```

---

## 流式输出

Elysia 支持 SSE（Server-Sent Events）流式响应：

```typescript
import { Elysia } from "elysia";

app.get("/chat/stream", async function* ({ query }) {
  const agent = createRAGAgent();
  
  const stream = await agent.stream({
    question: query.q,
    chatHistory: [],
  });
  
  for await (const chunk of stream) {
    if (chunk.output) {
      yield `data: ${JSON.stringify({ text: chunk.output })}\n\n`;
    }
  }
  
  yield `data: [DONE]\n\n`;
});
```

---

## 部署

### Docker Compose

```yaml
version: "3.8"
services:
  rag-api:
    build: .
    ports:
      - "3000:3000"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - QDRANT_URL=http://qdrant:6333
    depends_on:
      - qdrant

  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
    volumes:
      - qdrant_data:/qdrant/storage

volumes:
  qdrant_data:
```

---

## 延伸阅读

- [什么是 Agentic RAG？](../02-advanced-rag-intro/what-is-agentic-rag)
- [Milvus BM25 混合检索实战](./milvus-bm25-hybrid-retrieval)
