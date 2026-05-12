// @ts-check

/** @type {import('@docusaurus/plugin-content-docs').SidebarsConfig} */
const sidebars = {
  ragSidebar: [
    {
      type: 'doc',
      id: 'intro/intro',
      label: '🏠 首页导航',
    },
    {
      type: 'category',
      label: '📖 必读综述',
      collapsed: false,
      items: [
        'intro/what-is-rag',
        'intro/rag-evolution',
      ],
    },
    {
      type: 'category',
      label: '🚀 初识 Advanced RAG',
      collapsed: false,
      items: [
        'advanced-rag-intro/index',
        'advanced-rag-intro/introduction-to-rag',
        'advanced-rag-intro/rag-survey-keeping-llms-current',
        'advanced-rag-intro/complete-rag-survey',
        'advanced-rag-intro/what-is-agentic-rag',
        'advanced-rag-intro/advanced-rag-interpretation',
        'advanced-rag-intro/rag-charts-reference',
      ],
    },
    {
      type: 'category',
      label: '💡 深入 Advanced RAG',
      collapsed: false,
      items: [
        'advanced-rag-deep-dive/index',
        'advanced-rag-deep-dive/vector-search-fundamentals',
        'advanced-rag-deep-dive/multi-query-retrieval',
        'advanced-rag-deep-dive/hyde-hypothetical-document',
        'advanced-rag-deep-dive/reranking-strategies',
        'advanced-rag-deep-dive/hybrid-search',
        'advanced-rag-deep-dive/contextual-compression',
        'advanced-rag-deep-dive/indexing-optimization',
        'advanced-rag-deep-dive/parent-document-retriever',
        'advanced-rag-deep-dive/self-query-retriever',
        'advanced-rag-deep-dive/corrective-rag',
        'advanced-rag-deep-dive/self-rag',
        'advanced-rag-deep-dive/graph-rag',
      ],
    },
    {
      type: 'category',
      label: '⚙️ 实践 Advanced RAG',
      collapsed: false,
      items: [
        'advanced-rag-practice/index',
        'advanced-rag-practice/elysia-agentic-rag',
        'advanced-rag-practice/milvus-bm25-hybrid-retrieval',
        'advanced-rag-practice/qwen3-embedding-reranking-milvus',
        'advanced-rag-practice/dify-ollama-parking-rag',
      ],
    },
    {
      type: 'category',
      label: '🛠️ 从零到一 RAG 实战',
      collapsed: false,
      items: [
        'brag-tutorial/index',
        'brag-tutorial/01-query-understanding-transformation',
        'brag-tutorial/02-rag-fusion-advanced-query',
        'brag-tutorial/03-routing-query-construction',
        'brag-tutorial/04-indexing-advanced-retrieval',
        'brag-tutorial/05-reranking-ensemble',
        'brag-tutorial/references',
      ],
    },
    {
      type: 'category',
      label: '📊 RAG 项目实战分析',
      collapsed: false,
      items: [
        'rag-project-analysis/index',
        'rag-project-analysis/01-project-overview',
        'rag-project-analysis/02-pipeline-deep-dive',
        'rag-project-analysis/03-data-processing-indexing',
        'rag-project-analysis/04-key-projects-analysis',
        'rag-project-analysis/05-agent-capabilities',
      ],
    },
    {
      type: 'category',
      label: '🎤 组内分享指南',
      collapsed: false,
      items: [
        'sharing-guide/index',
        'sharing-guide/presentation-outline',
        'sharing-guide/concept-flow',
      ],
    },
  ],
};

module.exports = sidebars;
