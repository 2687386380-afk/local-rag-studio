# Local RAG Studio · 本地 RAG 检索与溯源工作台

一个**零依赖**的本地检索增强生成（RAG）工作台：后端仅用 Python 标准库实现结构感知分块、
BM25 + TF-IDF 混合检索与 Ollama 问答转发；前端是手写 HTML / CSS / JavaScript，
不引入任何 CDN、npm 包或构建工具。语料、检索、问答与引用溯源全部在本机完成。

> A zero-dependency local RAG workbench: the backend is pure Python standard library
> (structure-aware chunking, hybrid BM25 + TF-IDF retrieval, Ollama forwarding), and the
> frontend is hand-written HTML / CSS / JS with **no CDN, no npm, no build step**.

[中文](#中文文档) · [English](#english)

---

## 中文文档

### 1. 设计动机

个人技术笔记和文献散落在 Markdown / TXT 文件中，通用聊天模型既不知道这些私有内容，
回答专业问题时又容易产生幻觉。完整 RAG 方案通常需要向量数据库、嵌入模型和前端框架，
对一个本地笔记库来说过于沉重。这个项目想验证一个更小的命题：

- **只用 Python 标准库**能否搭出可用的检索增强问答闭环？
- 没有向量模型时，**BM25 + TF-IDF 稀疏检索**在个人语料上的召回是否够用？
- 前端不依赖任何 CDN，能否做到「命中高亮 + 引用溯源 + 得分可视化」的完整交互？

它是一个面向学习与自用的最小可运行样本：把 RAG 的每个环节（分块、分词、打分、提示词、
引用溯源）显式地暴露出来，便于观察和调参，而不是把一切封装进黑盒。

### 2. 核心特性

- **零第三方依赖**：Python 标准库 + 手写 CSS/JS；无 pip install、无 npm、无 CDN、无构建链。
- **结构感知分块**：识别 Markdown ATX 标题、`===` / `---` 下划线标题与「第X章」「一、」「1.2」
  式章节行；标题路径作为片段元数据；超长段落优先在句末标点二次切分，并推算行号区间。
- **中英混合分词**：中文按二元组（bigram）切分，无需词典；英文/数字按词切分并过滤停用词。
- **混合打分**：默认 `0.6 × BM25 归一化 + 0.4 × TF-IDF 余弦`，标题词项额外加权；
  权重可按请求覆盖，前端滑块实时调参并即时重检索。
- **检索体验**：命中关键词高亮、服务端检索耗时（ms）、片段一键展开、得分构成条形图、
  原文面板行级范围高亮与命中计数、深浅色主题（跟随系统，可手动切换并记忆）。
- **问答与溯源**：转发本机 Ollama（OpenAI 兼容端点），答案带 `[1]`、`[2]` 角标，
  点击角标定位原文行号区间；离线 Mock 模式不依赖 Ollama，用 Top-K 片段拼出带引用的摘要。
- **语料管理**：拖拽批量上传、删除、调整分块大小重建索引；文件签名（大小 + mtime）变化时自动重建。
- **可导出**：一键把问题、参数、带角标的回答与引用片段导出为 Markdown 笔记。

### 3. 架构

```
┌──────────────────────── 浏览器：纯静态页面（无构建 / 无 CDN） ────────────────────────┐
│ index.html + style.css + app.js                                                       │
│ 深浅色主题 · 命中高亮 · 片段展开 · 手写得分条形图 · 引用溯源 · Markdown 笔记导出          │
└───────────────▲─────────────────────────────────────────────────▲────────────────────┘
                │ fetch JSON                                      │ 静态资源
┌───────────────┴─────────────────────────────────────────────────┴────────────────────┐
│             server.py · ThreadingHTTPServer（默认 127.0.0.1:8091）                    │
│                                                                                       │
│  /api/search ──► HybridIndex.search(query, top_k, w_bm25, w_tfidf)                   │
│  /api/ask    ──► HybridIndex.search ──► build_messages ──► Ollama（或离线 Mock）       │
│                                                                                       │
│  HybridIndex = 内存倒排索引                                                           │
│              + BM25（k1=1.5, b=0.75, IDF 平滑）                                        │
│              + TF-IDF 余弦（1+log(tf) 词频）                                           │
│              + 片段自身章节标题 2× 词项加权                                             │
│        ▲                                                                              │
│  chunk_document：识别标题 → 段落聚合到块大小 → 句子级二次切分（保留行号区间）             │
│        ▲                                                                              │
│  docs_corpus/*.md|*.txt ── 文件签名(size+mtime)变化时自动重建索引                        │
└───────────────────────────────────────────────────┬───────────────────────────────────┘
                                                    │ 可选，OpenAI 兼容协议
                                          ┌─────────▼─────────┐
                                          │ Ollama :11434/v1  │ 未启动时可用离线 Mock 模式
                                          └───────────────────┘
```

一次问答的完整链路：

```
用户问题
  → tokenize（中文 bigram / 英文分词）
  → 倒排索引取候选片段
  → BM25 归一化 × 0.6 + TF-IDF 余弦 × 0.4（标题加权 2×）
  → Top-K 片段编号后拼入提示词
  → Ollama 生成（或 Mock 拼接）带 [n] 角标的回答
  → 前端把 [n] 渲染为可点击角标 → 定位原文行号区间并高亮
```

### 4. 快速开始

环境要求：Python 3.9+（本项目在 Python 3.14 上验证）。不需要安装任何第三方包。

```bash
# 进入项目目录
cd /d D:\Projects\local-rag-studio

# 启动（Windows 示例；任何 Python 3.9+ 解释器均可）
C:\msys64\ucrt64\bin\python.exe server.py
```

浏览器打开 <http://127.0.0.1:8091/>，即可检索 `docs_corpus/` 下预置的 3 份笔记。

可选参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--host` | `127.0.0.1` | 监听地址 |
| `--port` | `8091` | 监听端口 |
| `--chunk-size` | `600` | 初始分块大小（字符，范围 100~5000） |
| `--corpus` | `docs_corpus` | 语料目录（相对路径基于项目根目录） |
| `--ollama-timeout` | `180` | Ollama 请求超时（秒） |

使用 Ollama 问答（可选，未启动时切到离线 Mock 模式即可验证检索链路）：

```bash
ollama serve
ollama pull qwen3.5:9b
```

### 5. 目录结构

```
local-rag-studio/
├── server.py                  # 后端：分块 / 分词 / 混合检索 / HTTP API / Ollama 转发
├── index.html                 # 前端页面（零 CDN）
├── style.css                  # 手写样式（深浅色主题变量）
├── app.js                     # 前端逻辑（高亮 / 展开 / 手写图表 / 溯源）
├── docs_corpus/               # 语料目录（.md / .markdown / .txt）
│   ├── rag-architecture.md
│   ├── bm25-tfidf-notes.md
│   └── ollama-local-deploy.txt
├── tests/
│   └── test_rag.py            # 单元测试（分词 / 分块 / 排序 / 边界 / HTTP API）
└── README.md
```

### 6. 检索算法细节

**分词**：`tokenize()` 用正则把文本切成英文/数字词与连续汉字串。英文小写化并过滤停用词；
连续汉字按相邻两字切为 bigram（如「分块大小」→ 分块 / 块大 / 大小），单独成段的汉字
再按停用字过滤。无需词典即可覆盖绝大多数中文查询。

**BM25**（k1 = 1.5，b = 0.75，IDF 平滑保证恒为正）：

```
idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))
score(d, q) = Σ idf(t) · tf · (k1 + 1) / (tf + k1 · (1 - b + b · |d| / avgdl))
```

**TF-IDF 余弦**：词频取 `1 + ln(tf)`，`idf = ln((N + 1) / (df + 1)) + 1`，查询向量与片段
向量归一化后点积。

**融合**：BM25 得分除以候选集内最大值做归一化，再与余弦相似度按权重求和：

```
final = w_bm25 × (bm25 / max_bm25) + w_tfidf × cosine      默认 0.6 / 0.4
```

**标题加权**：分块时保留标题路径（面包屑），检索时只对路径末段——即片段自身所属章节标题——
做 2× 词项加权。祖先章节标题不会加权到所有子片段，避免「章节名出现在标题路径里就一路加分」
导致的假命中。

**边界处理**：空查询、纯标点、全停用词查询直接返回空结果；空语料 / 空目录不报错；
Top-K 与权重在 API 层做钳制，双权重同时为 0 时回退默认值；超大单行段落按句子切分，
子片段共享该行行号区间（展示粒度到行，不到列）。

### 7. API 一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/status` | 语料统计、分块大小、Ollama 在线状态与模型列表、默认参数、预设、权重 |
| `GET` | `/api/docs` | 文档列表（名称、字节数、行数、片段数） |
| `GET` | `/api/doc?name=xxx` | 读取文档原文（按行返回） |
| `POST` | `/api/upload` | `{"filename","content"}` 单文件；或 `{"files":[...]}` 批量，逐条返回 `ok` / `error` |
| `DELETE` | `/api/docs?name=xxx` | 从语料目录删除文档 |
| `POST` | `/api/reindex` | `{"chunk_size"}` 调整分块大小并重建索引 |
| `POST` | `/api/search` | `{"query","top_k","w_bm25","w_tfidf"}` → Top-K 片段 + `took_ms` |
| `POST` | `/api/ask` | `{"question","top_k","mode","model","num_ctx","temperature","top_p","w_bm25","w_tfidf"}` |

`mode` 取 `ollama`（默认）或 `mock`；`num_ctx` 范围 512~262144，默认 32768；
`presence_penalty` 在服务端恒为 0。`/api/search` 与 `/api/ask` 的 `took_ms` 为**服务端计时**：
前者仅覆盖检索阶段，后者覆盖检索 + 生成整个请求。

`/api/search` 返回示例：

```json
{
  "query": "分块策略",
  "top_k": 2,
  "weights": { "bm25": 0.6, "tfidf": 0.4 },
  "took_ms": 0.24,
  "results": [
    {
      "rank": 1,
      "doc": "rag-architecture.md",
      "title": "RAG 系统架构与实践笔记 / 2. 分块策略 / 2.1 按标题与段落分块",
      "start_line": 16,
      "end_line": 22,
      "score": 0.6533,
      "bm25": 13.0391,
      "bm25_norm": 0.9012,
      "tfidf": 0.2888,
      "matched_terms": ["分块策略"],
      "highlights": ["分块策略", "分块", "块策"],
      "text": "## 2. 分块策略 ..."
    }
  ]
}
```

### 8. 测试

```bash
C:\msys64\ucrt64\bin\python.exe -m unittest discover -s tests -v
```

测试共 **49 个用例**，全部不依赖 Ollama 与网络：

- 分词：中文 bigram、中英混合、停用词、纯标点、数字与 `num_ctx` 类标识符；
- 分块：ATX / 下划线标题路径、超长段落切分上界、空文档与仅标题文档、中英混合；
- 排序：中文 / 英文 / 混合查询 Top-1、标题加权、Top-K 边界、双权重为 0 回退；
- 边界：空查询、纯标点、未命中、空语料、缺失语料目录；
- 语料管理：写入 / 覆盖 / 删除、非法扩展名、路径穿越、GB18030 编码回退；
- HTTP API：在临时空闲端口启动真实 `ThreadingHTTPServer`，覆盖状态、文档、检索、
  Mock 问答、上传 / 批量上传、删除、重建索引、静态资源、404 与非法 JSON；
- 前端静态契约：HTML id 与 `app.js` 绑定一致、零外部 CDN / 远程资源、CSS 花括号配平与
  深浅色变量完整、JS 括号与字面量配平、`innerHTML` 汇聚点转义可证明、快捷键与无障碍
  标记、768px 三栏堆叠断点（含层叠顺序）、无硬编码用户路径、零第三方依赖。

### 9. 已知局限（实事求是）

- **中文为 bigram 分词，不是语言学分词**：专有名词与新词召回尚可，但同义改写、
  跨词边界的查询容易漏召回；这是无词典约束下的工程取舍。
- **只有稀疏检索**：没有嵌入模型与向量检索，语义相似但用词不同的片段无法命中；
  「混合」指 BM25 与 TF-IDF 两路词项检索的融合，并非稀疏 + 稠密。
- **分数只在单次查询内可比**：BM25 归一化依赖当次候选集的最大值，不同查询之间的
  得分不能横向比较。
- **索引全量驻留内存**：适合数万至数十万字符级的个人语料；文件变化时整库重建，
  没有增量索引，不适合大规模或高写入频率场景。
- **语料格式有限**：仅支持 `.md` / `.markdown` / `.txt`，不支持 PDF / OCR；
  单次请求体上限 8 MB。
- **行号粒度到行**：超长单行段落被切成多个子片段时共享同一行号区间，展示不会错位，
  但无法精确到列。
- **Ollama 输出质量取决于模型**：角标遵循度由系统提示与模型能力决定，可能仍需人工核对；
  Mock 模式只是模板拼接检索片段，并不生成新内容。
- **无鉴权、无 TLS**：默认只监听 `127.0.0.1`，面向本机单用户使用，请勿直接暴露到公网。
- **图表为手写 DOM 条形图**：为保持零依赖主动放弃了图表库，交互能力限于原生 tooltip。

---

## English

### 1. Motivation

Personal notes live in loose Markdown and TXT files that general-purpose chat models know
nothing about, and those models tend to hallucinate on specialized topics. A conventional
RAG stack (vector database, embedding model, frontend framework) is heavy for a local notes
folder. This project explores a smaller question:

- Can a usable retrieval-augmented loop be built with the **Python standard library only**?
- Without embeddings, is **sparse BM25 + TF-IDF retrieval** good enough for personal corpora?
- Can the UI ship **without any CDN** and still offer hit highlighting, citation tracing,
  and score visualization?

The result is a deliberately transparent reference implementation: every stage of RAG
(chunking, tokenization, scoring, prompting, citation tracing) is visible and tunable
instead of hidden behind a framework.

### 2. Highlights

- **Zero third-party dependencies**: Python stdlib backend; hand-written CSS/JS frontend;
  no pip, no npm, no CDN, no build pipeline.
- **Structure-aware chunking**: recognizes Markdown ATX headings, `===` / `---` underline
  headings, and Chinese section patterns; keeps heading breadcrumbs; splits overlong
  paragraphs at sentence boundaries while tracking source line ranges.
- **Mixed Chinese/English tokenization**: CJK bigrams without a dictionary; Latin words and
  numbers lowercased with stopword filtering.
- **Hybrid scoring**: `0.6 × normalized BM25 + 0.4 × TF-IDF cosine` by default, with a 2×
  boost for the chunk's own section heading. Weights are overridable per request and
  adjustable live in the UI.
- **Retrieval UX**: keyword highlighting, server-side latency (ms), expandable source
  snippets, a dependency-free score breakdown chart, line-level source highlighting with
  hit counts, and a light/dark theme that follows the system and remembers your choice.
- **Answering with citations**: forwards to a local Ollama (OpenAI-compatible) endpoint;
  answers carry `[n]` markers that jump to the exact source lines. An offline Mock mode
  works without Ollama by stitching Top-K snippets into a cited summary.
- **Corpus management**: drag-and-drop batch upload, delete, and re-index with a new chunk
  size; the index rebuilds automatically when file signatures (size + mtime) change.
- **Export**: one click turns the question, parameters, cited answer, and source snippets
  into a Markdown note.

### 3. Architecture

```
┌──────────────────────── Browser: static, no build, no CDN ─────────────────────────┐
│ index.html + style.css + app.js                                                    │
│ theme · keyword highlight · snippet expand · hand-rolled bar chart · citations      │
└───────────────▲──────────────────────────────────────────────▲─────────────────────┘
                │ fetch JSON                                   │ static assets
┌───────────────┴──────────────────────────────────────────────┴─────────────────────┐
│            server.py · ThreadingHTTPServer (127.0.0.1:8091 by default)             │
│                                                                                    │
│  /api/search ──► HybridIndex.search(query, top_k, w_bm25, w_tfidf)                │
│  /api/ask    ──► HybridIndex.search ──► build_messages ──► Ollama (or Mock)       │
│                                                                                    │
│  HybridIndex = in-memory inverted index                                            │
│              + BM25 (k1=1.5, b=0.75, smoothed IDF)                                 │
│              + TF-IDF cosine (1+log(tf) term frequency)                            │
│              + 2× boost on the chunk's own heading terms                           │
│        ▲                                                                           │
│  chunk_document: headings → paragraph aggregation → sentence splitting (line refs) │
│        ▲                                                                           │
│  docs_corpus/*.md|*.txt ── auto-rebuild on file signature (size+mtime) change       │
└───────────────────────────────────────────────┬────────────────────────────────────┘
                                                │ optional, OpenAI-compatible
                                      ┌─────────▼─────────┐
                                      │ Ollama :11434/v1  │ fall back to offline Mock
                                      └───────────────────┘
```

Request flow:

```
question
  → tokenize (CJK bigrams / Latin words)
  → candidate chunks from the inverted index
  → 0.6 × normalized BM25 + 0.4 × TF-IDF cosine (2× own-heading boost)
  → number Top-K chunks and build the prompt
  → Ollama generation (or Mock stitching) with [n] markers
  → clickable [n] in the UI → jump to and highlight the source line range
```

### 4. Quick start

Requirements: Python 3.9+ (verified on Python 3.14). No packages to install.

```bash
cd /d D:\Projects\local-rag-studio

# Windows example; any Python 3.9+ interpreter works
C:\msys64\ucrt64\bin\python.exe server.py
```

Open <http://127.0.0.1:8091/>. Three sample notes in `docs_corpus/` are indexed on startup.

Optional flags:

| Flag | Default | Description |
| --- | --- | --- |
| `--host` | `127.0.0.1` | Bind address |
| `--port` | `8091` | Listen port |
| `--chunk-size` | `600` | Initial chunk size in characters (100–5000) |
| `--corpus` | `docs_corpus` | Corpus directory (relative to the project root) |
| `--ollama-timeout` | `180` | Ollama request timeout in seconds |

Optional Ollama setup (switch to offline Mock mode if it is not running):

```bash
ollama serve
ollama pull qwen3.5:9b
```

### 5. Project layout

```
local-rag-studio/
├── server.py                  # backend: chunking / tokenizing / hybrid retrieval / API
├── index.html                 # static page (no CDN)
├── style.css                  # hand-written theme variables (dark / light)
├── app.js                     # frontend logic: highlight / expand / chart / tracing
├── docs_corpus/               # corpus (.md / .markdown / .txt)
├── tests/test_rag.py          # unit + HTTP API tests
└── README.md
```

### 6. Retrieval details

**Tokenization**: a regex splits text into Latin/number words and CJK runs. Latin words are
lowercased and stopword-filtered; each CJK run becomes overlapping bigrams (e.g. 分块大小 →
分块 / 块大 / 大小). No dictionary is required.

**BM25** (k1 = 1.5, b = 0.75, smoothed IDF so it stays positive):

```
idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))
score(d, q) = Σ idf(t) · tf · (k1 + 1) / (tf + k1 · (1 - b + b · |d| / avgdl))
```

**TF-IDF cosine**: term frequency is `1 + ln(tf)`, `idf = ln((N + 1) / (df + 1)) + 1`,
and the query/chunk vectors are normalized before the dot product.

**Fusion**: BM25 is divided by the maximum score within the current candidate set, then
combined with cosine under configurable weights:

```
final = w_bm25 × (bm25 / max_bm25) + w_tfidf × cosine      default 0.6 / 0.4
```

**Heading boost**: only the last segment of the heading breadcrumb (the chunk's own
section) receives the 2× term boost. Ancestor headings are not injected into every child
chunk, which avoids false positives where a chapter title inflates all subsections.

**Edge handling**: empty queries, punctuation-only queries, and all-stopword queries return
empty results; empty corpora or missing directories are stable; Top-K and weights are
clamped at the API boundary; all-zero weights fall back to the defaults; overlong
single-line paragraphs are split by sentence and share the same line range (line-level,
not column-level, granularity).

### 7. API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/status` | Corpus stats, chunk size, Ollama status/models, defaults, presets, weights |
| `GET` | `/api/docs` | Document list (name, bytes, lines, chunks) |
| `GET` | `/api/doc?name=xxx` | Raw document lines |
| `POST` | `/api/upload` | Single `{"filename","content"}` or batch `{"files":[...]}` |
| `DELETE` | `/api/docs?name=xxx` | Delete a document from the corpus directory |
| `POST` | `/api/reindex` | `{"chunk_size"}` rebuild the index |
| `POST` | `/api/search` | `{"query","top_k","w_bm25","w_tfidf"}` → Top-K chunks + `took_ms` |
| `POST` | `/api/ask` | `{"question","top_k","mode","model","num_ctx","temperature","top_p","w_bm25","w_tfidf"}` |

`mode` is `ollama` (default) or `mock`. `num_ctx` ranges from 512 to 262144 (default
32768). `presence_penalty` is locked to 0 server-side. `took_ms` is **server-measured**:
retrieval only for `/api/search`, retrieval + generation for `/api/ask`.

### 8. Tests

```bash
C:\msys64\ucrt64\bin\python.exe -m unittest discover -s tests -v
```

**49 test cases**, none requiring Ollama or network access: tokenization, chunking,
ranking, edge inputs, corpus management (including path traversal and encoding fallback),
a real `ThreadingHTTPServer` on an ephemeral port covering status, docs, search,
Mock ask, upload/delete, reindex, static assets, 404s, and malformed JSON, plus static
frontend contracts (HTML id ↔ `app.js` bindings, zero CDN/remote assets, CSS brace and
theme-variable completeness, JS bracket/literal balance, provable `innerHTML` escaping,
keyboard and a11y markers, the 768px stacking breakpoint, no hardcoded user paths, and
zero third-party dependencies).

### 9. Known limitations (honest list)

- **CJK bigrams, not linguistic segmentation**: decent recall for common terms, but
  synonym rewrites and cross-boundary queries can be missed.
- **Sparse retrieval only**: no embeddings or vector search; "hybrid" here means BM25 +
  TF-IDF fusion, not sparse + dense.
- **Scores are query-local**: BM25 normalization uses the current candidate maximum, so
  scores from different queries are not comparable.
- **In-memory, full-rebuild index**: fine for personal corpora of tens to hundreds of
  thousands of characters; no incremental indexing.
- **Limited file types**: `.md` / `.markdown` / `.txt` only, no PDF/OCR; 8 MB body cap.
- **Line-level granularity**: sub-chunks of a single overlong line share that line's range;
  highlighting never points at the wrong line, but cannot target a column.
- **Citation quality depends on the model**: Ollama may still deviate from the `[n]`
  instruction; Mock mode only stitches snippets and does not generate new text.
- **No auth, no TLS**: binds to `127.0.0.1` by default for local single-user use; do not
  expose it publicly.
- **Hand-rolled DOM chart**: a deliberate zero-dependency trade-off with native tooltips
  only.
