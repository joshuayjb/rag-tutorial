// @ts-check
const { themes } = require('prism-react-renderer');
const lightTheme = themes.github;
const darkTheme = themes.dracula;

/** @type {import('@docusaurus/types').Config} */
const config = {
  title: 'RAG 知识库',
  tagline: '全面系统的 RAG（检索增强生成）技术学习教程',
  favicon: 'img/favicon.ico',

  url: 'https://your-domain.com',
  baseUrl: '/',

  organizationName: 'your-org',
  projectName: 'rag-docs',

  onBrokenLinks: 'warn',
  onBrokenMarkdownLinks: 'warn',

  i18n: {
    defaultLocale: 'zh-Hans',
    locales: ['zh-Hans'],
  },

  presets: [
    [
      'classic',
      /** @type {import('@docusaurus/preset-classic').Options} */
      ({
        docs: {
          sidebarPath: './sidebars.js',
          routeBasePath: 'docs',
          showLastUpdateTime: true,
        },
        blog: false,
        theme: {
          customCss: './src/css/custom.css',
        },
      }),
    ],
  ],

  themeConfig:
    /** @type {import('@docusaurus/preset-classic').ThemeConfig} */
    ({
      navbar: {
        title: 'RAG 知识库',
        logo: {
          alt: 'RAG Logo',
          src: 'img/logo.svg',
        },
        items: [
          {
            type: 'docSidebar',
            sidebarId: 'ragSidebar',
            position: 'left',
            label: '教程文档',
          },
          {
            href: 'https://github.com/foreveryh/Awesome-LLM-RAG-tutorial',
            label: '参考项目',
            position: 'right',
          },
        ],
      },
      footer: {
        style: 'dark',
        links: [
          {
            title: '教程分类',
            items: [
              { label: '初识 Advanced RAG', to: '/docs/advanced-rag-intro/' },
              { label: '深入 Advanced RAG', to: '/docs/advanced-rag-deep-dive/' },
              { label: '实践 Advanced RAG', to: '/docs/advanced-rag-practice/' },
              { label: '从零到一 RAG 实战', to: '/docs/brag-tutorial/' },
              { label: 'RAG 项目实战分析', to: '/docs/rag-project-analysis/' },
            ],
          },
          {
            title: '资源',
            items: [
              {
                label: 'GitHub',
                href: 'https://github.com/foreveryh/Awesome-LLM-RAG-tutorial',
              },
              {
                label: 'Docusaurus',
                href: 'https://docusaurus.io',
              },
            ],
          },
        ],
        copyright: `Copyright © ${new Date().getFullYear()} RAG 知识库. Built with Docusaurus.`,
      },
      prism: {
        theme: lightTheme,
        darkTheme: darkTheme,
        additionalLanguages: ['python', 'bash', 'json', 'yaml'],
      },
      colorMode: {
        defaultMode: 'light',
        disableSwitch: false,
        respectPrefersColorScheme: true,
      },
    }),
};

module.exports = config;
