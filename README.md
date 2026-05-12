# 📚 RAG 知识库 - Comprehensive RAG Tutorial & Documentation

<div align="center">

![RAG](https://img.shields.io/badge/RAG-Retrieval--Augmented%20Generation-blue)
![Built with Docusaurus](https://img.shields.io/badge/Built%20with-Docusaurus%203.7-green)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Language](https://img.shields.io/badge/Language-Chinese-red)

**A comprehensive, systematic learning tutorial for RAG (Retrieval-Augmented Generation) technology**

[📖 Documentation](#-documentation) • [🚀 Quick Start](#-quick-start) • [📂 Project Structure](#-project-structure) • [🤝 Contributing](#-contributing)

</div>

---

## 📖 Overview

**RAG 知识库** is a comprehensive documentation site dedicated to teaching **Retrieval-Augmented Generation (RAG)** - a cutting-edge AI technique that combines external knowledge bases with Large Language Models (LLMs) to enhance accuracy, timeliness, and reliability.

This project serves as a complete learning resource covering everything from RAG fundamentals to advanced implementations and real-world applications.

### 🎯 Why RAG?

RAG solves critical limitations of standalone LLMs:

| Problem | RAG Solution |
|---------|-------------|
| **Knowledge Cutoff** | Access real-time and up-to-date external knowledge |
| **Hallucinations** | Generate responses based on retrieved factual documents |
| **Private Data Access** | Integrate enterprise knowledge bases seamlessly |
| **Context Limitations** | Retrieve only the most relevant information chunks |
| **Update Costs** | Update knowledge base without retraining the model |

---

## 📚 Documentation

This knowledge base is organized into **7 major sections**:

### 1. **📖 Essential Overview** (`/docs/intro/`)
   - What is RAG and why it matters
   - Evolution of RAG technology
   - Foundation concepts and principles

### 2. **🚀 Introduction to Advanced RAG** (`/docs/02-advanced-rag-intro/`)
   - RAG fundamentals and surveys
   - Comprehensive RAG methodologies
   - Introduction to Agentic RAG
   - Visual charts and references

### 3. **💡 Deep Dive into Advanced RAG** (`/docs/03-advanced-rag-deep-dive/`)
   - **Vector Search Fundamentals** - Core retrieval techniques
   - **Multi-Query Retrieval** - Query expansion strategies
   - **HyDE** - Hypothetical document embeddings
   - **Reranking Strategies** - Improving retrieval quality
   - **Hybrid Search** - Combining dense and sparse retrieval
   - **Contextual Compression** - Reducing noise in context
   - **Indexing Optimization** - Efficient document indexing
   - **Parent Document Retriever** - Hierarchical document retrieval
   - **Self-Query Retriever** - Query self-understanding
   - **Corrective RAG** - Error correction mechanisms
   - **Self-RAG** - Self-reflective retrieval
   - **Graph RAG** - Knowledge graph integration

### 4. **⚙️ Practical Advanced RAG** (`/docs/04-advanced-rag-practice/`)
   - Real-world implementations using popular frameworks
   - Elysia with Agentic RAG
   - Milvus with BM25 hybrid retrieval
   - Qwen embeddings with reranking and Milvus
   - Dify + Ollama practical tutorials

### 5. **🛠️ From Zero to One RAG Tutorial** (`/docs/05-brag-tutorial/`)
   - Complete step-by-step RAG system building
   - Query understanding and transformation
   - RAG Fusion and advanced query techniques
   - Intelligent routing and query construction
   - Advanced indexing and retrieval optimization
   - Reranking and ensemble methods

### 6. **📊 Real Project Analysis** (`/docs/06-rag-project-analysis/`)
   - In-depth analysis of production RAG systems
   - Pipeline deep dives
   - Data processing and indexing strategies
   - Key projects case studies
   - Agent capabilities and architectures

### 7. **🎤 Team Sharing Guide** (`/docs/07-sharing-guide/`)
   - Presentation materials and outlines
   - Concept flows for teaching
   - Team knowledge sharing resources

---

## 🚀 Quick Start

### Prerequisites

- **Node.js** >= 18.0
- **Yarn** or **npm** package manager

### Installation

```bash
# Using Yarn (recommended)
yarn

# Or using npm
npm install
```

### Local Development

```bash
# Start the development server
yarn start
```

This command:
- Starts a local development server (default: `http://localhost:3000`)
- Opens your browser automatically
- Hot-reloads changes in real-time without server restart

### Build for Production

```bash
# Generate static site
yarn build
```

Output is generated in the `build/` directory and can be deployed to any static hosting service.

### Preview Built Site

```bash
# Serve the production build locally
yarn serve
```

---

## 📂 Project Structure

```
rag-doc/
├── docs/                           # Documentation content
│   ├── intro.md                   # Main introduction
│   ├── 01-intro/                  # RAG fundamentals
│   ├── 02-advanced-rag-intro/     # Introduction to Advanced RAG
│   ├── 03-advanced-rag-deep-dive/ # Deep technical techniques
│   ├── 04-advanced-rag-practice/  # Real-world implementations
│   ├── 05-brag-tutorial/          # Complete RAG system building
│   ├── 06-rag-project-analysis/   # Production system analysis
│   └── 07-sharing-guide/          # Team sharing materials
├── blog/                          # Blog posts (optional)
├── src/
│   ├── components/                # React components
│   ├── css/                       # Custom styles
│   └── pages/                     # Custom pages
├── static/                        # Static assets (images, etc.)
├── docusaurus.config.js          # Site configuration
├── sidebars.js                   # Documentation structure
├── package.json                  # Dependencies
└── README.md                     # This file
```

---

## 🔧 Available Commands

| Command | Description |
|---------|-------------|
| `yarn start` | Start development server with hot reload |
| `yarn build` | Build static site for production |
| `yarn serve` | Preview production build locally |
| `yarn swizzle` | Customize Docusaurus components |
| `yarn clear` | Clear build cache |
| `yarn deploy` | Deploy to GitHub Pages (with proper config) |
| `yarn write-translations` | Extract translatable strings |
| `yarn write-heading-ids` | Generate heading IDs automatically |

---

## 🌐 Deployment

### GitHub Pages

Update `docusaurus.config.js` with your repository details:

```javascript
const config = {
  url: 'https://yourusername.github.io',
  baseUrl: '/repo-name/',
  organizationName: 'yourusername',
  projectName: 'repo-name',
  // ... other config
};
```

Deploy with SSH:
```bash
USE_SSH=true yarn deploy
```

Or with GitHub username:
```bash
GIT_USER=yourusername yarn deploy
```

### Other Hosting Services

Simply upload the contents of the `build/` directory to any static hosting service (Netlify, Vercel, AWS S3, etc.).

---

## 🎨 Features

- ✅ **Comprehensive RAG Coverage** - From basics to advanced implementations
- ✅ **Interactive Documentation** - Built with Docusaurus for excellent UX
- ✅ **Code Examples** - Real-world implementations and tutorials
- ✅ **Multiple Frameworks** - Examples with Elysia, Milvus, Qwen, Ollama, and Dify
- ✅ **Dark Mode Support** - Comfortable reading experience
- ✅ **Search Functionality** - Easily find content
- ✅ **Responsive Design** - Works on desktop and mobile
- ✅ **SEO Optimized** - Better visibility in search engines
- ✅ **Last Update Tracking** - Know when content was last updated
- ✅ **Bilingual Ready** - Prepared for future internationalization

---

## 📝 Contributing

Contributions are welcome! To contribute:

1. **Fork the repository**
   ```bash
   git clone https://github.com/your-username/rag-doc.git
   cd rag-doc
   ```

2. **Create a feature branch**
   ```bash
   git checkout -b feature/add-new-tutorial
   ```

3. **Make your changes**
   - Add or update documentation in the `docs/` directory
   - Follow the existing markdown structure
   - Add frontmatter with proper `id`, `title`, and `sidebar_position`

4. **Test locally**
   ```bash
   yarn start
   ```

5. **Commit and push**
   ```bash
   git add .
   git commit -m "docs: add new RAG technique tutorial"
   git push origin feature/add-new-tutorial
   ```

6. **Create a Pull Request**
   - Describe your changes clearly
   - Reference any related issues

### Markdown Frontmatter Template

```markdown
---
id: unique-identifier
title: Your Tutorial Title
sidebar_label: Short Label
sidebar_position: 1
---

# Your Tutorial Title

Content here...
```

---

## 📖 Technologies Used

- **[Docusaurus 3.7](https://docusaurus.io/)** - Static site generator
- **[React 19](https://react.dev/)** - UI library
- **[MDX](https://mdxjs.com/)** - Markdown + React components
- **[Prism React Renderer](https://github.com/formidablelabs/prism-react-renderer)** - Code syntax highlighting
- **[Webpack 5](https://webpack.js.org/)** - Module bundler

---

## 📄 License

This project is licensed under the **MIT License** - see the LICENSE file for details.

---

## 🤝 Related Projects

- [Awesome LLM RAG Tutorial](https://github.com/foreveryh/Awesome-LLM-RAG-tutorial) - Referenced RAG projects and resources

---

## 📧 Contact & Support

- **Issues**: Report bugs or suggest features via [GitHub Issues](https://github.com/yourusername/rag-doc/issues)
- **Discussions**: Join community discussions
- **Feedback**: We'd love to hear your suggestions!

---

## 🙏 Acknowledgments

This knowledge base is built upon community knowledge, research papers, and practical implementations in the RAG field. Special thanks to all contributors and the open-source community.

---

<div align="center">

**Made with ❤️ for the AI and RAG community**

⭐ If you find this helpful, please consider giving it a star!

</div>
