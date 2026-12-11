#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""本地轻量 RAG 文献与技术笔记检索引擎（纯 Python 标准库，零第三方依赖）。

能力：
  * 读取 docs_corpus/ 下的 Markdown / TXT 文档，按标题与段落智能分块
  * BM25 + TF-IDF 混合检索（纯 Python 实现），支持关键词权重（标题加权）
  * /api/search 检索接口：Top-K 片段、来源文件、行号区间、相关性得分
  * /api/ask   问答接口：转发本机 Ollama（OpenAI 兼容端点）或离线 Mock 引用生成

启动：
  C:\\msys64\\ucrt64\\bin\\python.exe server.py
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

BASE_DIR = Path(__file__).resolve().parent
CORPUS_DIRNAME = "docs_corpus"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8091
DEFAULT_CHUNK_SIZE = 600
DEFAULT_TOP_K = 5

OLLAMA_BASE = "http://localhost:11434/v1"
DEFAULT_MODEL = "qwen3.5:9b"
LOCKED_PRESENCE_PENALTY = 0
DEFAULT_NUM_CTX = 32768
MIN_NUM_CTX = 512
MAX_NUM_CTX = 262144
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TOP_P = 0.9
DEFAULT_OLLAMA_TIMEOUT = 180

# 面向 12GB 显存的安全预设：上下文窗口过大时 KV 缓存会挤爆显存并回退 CPU。
MODEL_PRESETS: dict[str, dict] = {
    "qwen3.5:9b": {"num_ctx": 32768, "presence_penalty": LOCKED_PRESENCE_PENALTY},
    "nemotron-cascade:14b": {
        "num_ctx": 16384,
        "temperature": 0.6,
        "top_p": 0.95,
        "presence_penalty": LOCKED_PRESENCE_PENALTY,
    },
}

MAX_BODY_BYTES = 8 * 1024 * 1024
ALLOWED_EXT = {".md", ".markdown", ".txt"}

BM25_K1 = 1.5
BM25_B = 0.75
HEADING_BOOST = 2.0
W_BM25 = 0.6
W_TFIDF = 0.4

STOP_LATIN = {
    "the", "a", "an", "of", "and", "or", "is", "are", "was", "were", "to", "in",
    "on", "for", "with", "as", "at", "by", "be", "it", "this", "that", "we", "you",
    "from", "can", "will", "not", "if", "then",
}
STOP_CJK_SINGLE = set("的了是在和与或等也就而及对为中有这那你我他它吗呢吧并被把从到上下不都只更再")

TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_+\-.]*|[\u4e00-\u9fff]+")
SENTENCE_RE = re.compile(r"[^。！？!?;；\n]*[。！？!?;；\n]?")
HEADING_ATX_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
UNDERLINE_RE = re.compile(r"^(={3,}|-{3,})\s*$")
HEADING_TXT_RE = re.compile(
    r"^(?:第[一二三四五六七八九十百0-9]+[章节部分篇]\s*\S.*"
    r"|[一二三四五六七八九十]+、\s*\S.*"
    r"|\d+(?:\.\d+){0,3}[.、]?\s+\S.*)$"
)


# --------------------------------------------------------------------------
# 分词
# --------------------------------------------------------------------------
def _is_cjk(piece: str) -> bool:
    return "\u4e00" <= piece[0] <= "\u9fff"


def tokenize(text: str) -> list[str]:
    """英文/数字按词切分，中文按二元组切分（无需词典即可支持中文检索）。"""
    tokens: list[str] = []
    for match in TOKEN_RE.finditer(text):
        piece = match.group(0)
        if _is_cjk(piece):
            if len(piece) == 1:
                if piece not in STOP_CJK_SINGLE:
                    tokens.append(piece)
            else:
                for i in range(len(piece) - 1):
                    tokens.append(piece[i:i + 2])
        else:
            token = piece.lower()
            if token not in STOP_LATIN and (len(token) > 1 or token.isdigit()):
                tokens.append(token)
    return tokens


def query_phrases(query: str) -> list[str]:
    """从查询中提取用于高亮的表层短语（中文连续串 / 英文单词）。"""
    phrases: list[str] = []
    for match in TOKEN_RE.finditer(query):
        piece = match.group(0)
        if _is_cjk(piece):
            if len(piece) >= 2 or piece not in STOP_CJK_SINGLE:
                phrases.append(piece)
        else:
            token = piece.lower()
            if token not in STOP_LATIN:
                phrases.append(token)
    return list(dict.fromkeys(phrases))


# --------------------------------------------------------------------------
# 智能分块
# --------------------------------------------------------------------------
def _detect_heading(line: str):
    match = HEADING_ATX_RE.match(line)
    if match:
        return len(match.group(1)), match.group(2).strip()
    stripped = line.strip()
    if (
        len(stripped) <= 48
        and not stripped.startswith(("-", "*", ">", "|", "```"))
        and not stripped.endswith(("。", "；", ";", "，", ","))
        and HEADING_TXT_RE.match(stripped)
    ):
        return 1, stripped
    return None


def _path(stack: list[tuple[int, str]]) -> str:
    return " / ".join(title for _, title in stack)


def _split_units(text: str) -> list[dict]:
    """按标题与空行切分为最小单元，保留行号与标题路径。"""
    units: list[dict] = []
    stack: list[tuple[int, str]] = []
    buffer: list[tuple[int, str]] = []

    def flush() -> None:
        if buffer:
            units.append({
                "text": "\n".join(line for _, line in buffer),
                "start": buffer[0][0],
                "end": buffer[-1][0],
                "heading": False,
                "title": _path(stack),
            })
            buffer.clear()

    for lineno, raw in enumerate(text.split("\n"), start=1):
        line = raw.rstrip()
        if not line.strip():
            flush()
            continue
        underline = UNDERLINE_RE.match(line.strip())
        if underline:
            if buffer and len(buffer[-1][1].strip()) <= 60:
                head_line, head_text = buffer.pop()
                flush()
                level = 1 if underline.group(1)[0] == "=" else 2
                title = head_text.strip()
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, title))
                units.append({
                    "text": title,
                    "start": head_line,
                    "end": head_line,
                    "heading": True,
                    "title": _path(stack),
                })
            continue
        heading = _detect_heading(line)
        if heading:
            flush()
            level, title = heading
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            units.append({
                "text": line.strip(),
                "start": lineno,
                "end": lineno,
                "heading": True,
                "title": _path(stack),
            })
        else:
            buffer.append((lineno, line))
    flush()
    return units


def _split_long_unit(unit: dict, chunk_size: int) -> list[dict]:
    """超长段落按句边界二次切分，行号按换行数精确推算。"""
    pieces: list[str] = []
    current = ""
    for sentence in SENTENCE_RE.findall(unit["text"]):
        if not sentence:
            continue
        while len(sentence) > chunk_size:
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:chunk_size])
            sentence = sentence[chunk_size:]
        if current and len(current) + len(sentence) > chunk_size:
            pieces.append(current)
            current = sentence
        else:
            current += sentence
    if current:
        pieces.append(current)

    result: list[dict] = []
    line = unit["start"]
    for piece in pieces:
        newlines = piece.count("\n")
        result.append({
            "text": piece,
            "start": line,
            "end": min(line + newlines, unit["end"]),
            "heading": False,
            "title": unit["title"],
        })
        line += newlines
    return result


def chunk_document(text: str, chunk_size: int) -> list[dict]:
    """将文档切分为片段：标题开启新块，正文段落累计到 chunk_size 后落块。"""
    chunk_size = max(1, int(chunk_size))  # 防止 0/负数导致超长段落切分死循环
    units = _split_units(text)
    chunks: list[dict] = []
    parts: list[dict] = []
    length = 0

    def has_body() -> bool:
        return any(not p["heading"] for p in parts)

    def flush() -> None:
        nonlocal parts, length
        if parts and has_body():
            # 标题取片段内最后一个标题路径（最具体章节），而不是最外层章节
            title = next(
                (part["title"] for part in reversed(parts) if part["heading"]),
                parts[0]["title"],
            )
            chunks.append({
                "text": "\n\n".join(p["text"] for p in parts).strip(),
                "start": parts[0]["start"],
                "end": parts[-1]["end"],
                "title": title,
            })
        parts = []
        length = 0

    for unit in units:
        if unit["heading"]:
            if has_body():
                flush()
            parts.append(unit)
            length += len(unit["text"])
            continue
        pieces = [unit] if len(unit["text"]) <= chunk_size else _split_long_unit(unit, chunk_size)
        for piece in pieces:
            if has_body() and length + len(piece["text"]) > chunk_size:
                flush()
            parts.append(piece)
            length += len(piece["text"])
    flush()
    return chunks


# --------------------------------------------------------------------------
# 混合检索索引
# --------------------------------------------------------------------------
class HybridIndex:
    """BM25 + TF-IDF 余弦相似度混合检索。"""

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.n = len(chunks)
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        self.doc_freq: Counter = Counter()
        self.lengths: list[int] = []
        self.norms: list[float] = []

        tfs: list[Counter] = []
        for idx, chunk in enumerate(chunks):
            tokens = tokenize(chunk["text"])
            tf = Counter(tokens)
            # 只用标题路径的末段（片段自身章节）加权；祖先章节不应注入所有子片段
            own_heading = (chunk.get("title") or "").rsplit("/", 1)[-1].strip()
            for term in tokenize(own_heading):
                tf[term] += HEADING_BOOST
            tfs.append(tf)
            for term, freq in tf.items():
                self.postings[term].append((idx, freq))
                self.doc_freq[term] += 1
            self.lengths.append(max(1, len(tokens)))

        self.avgdl = (sum(self.lengths) / self.n) if self.n else 1.0
        self.idf_bm25 = {
            term: math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            for term, df in self.doc_freq.items()
        }
        self.idf_tfidf = {
            term: math.log((self.n + 1) / (df + 1)) + 1
            for term, df in self.doc_freq.items()
        }
        for tf in tfs:
            self.norms.append(math.sqrt(sum(
                ((1 + math.log(freq)) * self.idf_tfidf[term]) ** 2
                for term, freq in tf.items()
            )) or 1.0)

    def search(self, query: str, top_k: int, w_bm25: float = W_BM25, w_tfidf: float = W_TFIDF) -> list[dict]:
        if w_bm25 <= 0 and w_tfidf <= 0:  # 双权重均为 0 时回退默认值，避免全部得分恒为 0
            w_bm25, w_tfidf = W_BM25, W_TFIDF
        q_tokens = tokenize(query)
        if not q_tokens or not self.n:
            return []

        qtf = Counter(q_tokens)
        q_terms = {term: freq for term, freq in qtf.items() if term in self.postings}
        if not q_terms:
            return []

        candidate_tf: dict[int, dict[str, float]] = defaultdict(dict)
        for term in q_terms:
            for idx, freq in self.postings[term]:
                candidate_tf[idx][term] = freq

        q_weights = {t: (1 + math.log(f)) * self.idf_tfidf[t] for t, f in q_terms.items()}
        q_norm = math.sqrt(sum(w * w for w in q_weights.values())) or 1.0

        raw: list[tuple[int, float, float]] = []
        for idx, tf_map in candidate_tf.items():
            bm25 = 0.0
            dot = 0.0
            dl = self.lengths[idx]
            for term, freq in tf_map.items():
                bm25 += q_terms[term] * self.idf_bm25[term] * (freq * (BM25_K1 + 1)) / (
                    freq + BM25_K1 * (1 - BM25_B + BM25_B * dl / self.avgdl)
                )
                dot += q_weights[term] * (1 + math.log(freq)) * self.idf_tfidf[term]
            cosine = dot / (q_norm * self.norms[idx])
            raw.append((idx, bm25, cosine))

        max_bm25 = max((item[1] for item in raw), default=0.0) or 1.0
        phrases = query_phrases(query)

        results = []
        for idx, bm25, cosine in raw:
            chunk = self.chunks[idx]
            bm25_norm = bm25 / max_bm25
            score = w_bm25 * bm25_norm + w_tfidf * cosine
            lowered = chunk["text"].lower()
            matched = [p for p in phrases if p.lower() in lowered]
            highlights = list(dict.fromkeys(matched + [t for t in q_terms if t in lowered]))
            results.append({
                "chunk_id": idx,
                "doc": chunk["doc"],
                "title": chunk["title"],
                "start_line": chunk["start"],
                "end_line": chunk["end"],
                "score": round(score, 4),
                "bm25": round(bm25, 4),
                "bm25_norm": round(bm25_norm, 4),
                "tfidf": round(cosine, 4),
                "matched_terms": matched,
                "highlights": highlights,
                "text": chunk["text"],
            })

        results.sort(key=lambda r: (-r["score"], r["doc"], r["start_line"]))
        return results[:max(1, top_k)]


# --------------------------------------------------------------------------
# 语料管理
# --------------------------------------------------------------------------
def read_text(path: Path) -> str:
    data = path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


class Corpus:
    def __init__(self, root: Path, chunk_size: int):
        self.root = root
        self.chunk_size = chunk_size
        self.lock = threading.RLock()
        self.docs: list[dict] = []
        self.index = HybridIndex([])
        self._signature: tuple = ()

    def _files(self) -> list[Path]:
        if not self.root.is_dir():
            return []
        return sorted(
            p for p in self.root.rglob("*")
            if p.is_file() and p.suffix.lower() in ALLOWED_EXT
        )

    def _compute_signature(self) -> tuple:
        signature = []
        for path in self._files():
            stat = path.stat()
            signature.append((str(path), stat.st_size, stat.st_mtime_ns))
        return tuple(signature)

    def ensure_fresh(self) -> None:
        with self.lock:
            signature = self._compute_signature()
            if signature != self._signature:
                self._rebuild(signature)

    def set_chunk_size(self, chunk_size: int) -> None:
        with self.lock:
            self.chunk_size = chunk_size
            self._rebuild(self._compute_signature())

    def _rebuild(self, signature: tuple) -> None:
        chunks: list[dict] = []
        docs: list[dict] = []
        for path in self._files():
            name = path.relative_to(self.root).as_posix()
            text = read_text(path)
            doc_chunks = chunk_document(text, self.chunk_size)
            for chunk in doc_chunks:
                chunk["doc"] = name
            chunks.extend(doc_chunks)
            docs.append({
                "name": name,
                "bytes": path.stat().st_size,
                "lines": text.count("\n") + 1,
                "chunks": len(doc_chunks),
            })
        self.docs = docs
        self.index = HybridIndex(chunks)
        self._signature = signature

    def status(self) -> dict:
        self.ensure_fresh()
        return {
            "doc_count": len(self.docs),
            "chunk_count": self.index.n,
            "vocab_size": len(self.index.postings),
            "chunk_size": self.chunk_size,
            "corpus_dir": self.root.name,
        }

    def doc_lines(self, name: str) -> dict:
        self.ensure_fresh()
        path = self._safe_path(name)
        if not path.is_file():
            raise FileNotFoundError(name)
        text = read_text(path)
        return {
            "name": path.relative_to(self.root).as_posix(),
            "lines": text.split("\n"),
            "total_lines": text.count("\n") + 1,
        }

    def write_doc(self, filename: str, content: str) -> dict:
        raw_name = (filename or "").replace("\\", "/").split("/")[-1].strip()
        raw_name = re.sub(r'[\\/:*?"<>|]', "_", raw_name)
        stem, ext = Path(raw_name).stem, Path(raw_name).suffix.lower()
        if not stem or ext not in ALLOWED_EXT:
            raise ValueError("仅支持 .md / .markdown / .txt 文件，且文件名不能为空")
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{stem}{ext}"
        replaced = path.exists()
        path.write_text(content, encoding="utf-8")
        return {"name": path.name, "replaced": replaced}

    def delete_doc(self, name: str) -> str:
        path = self._safe_path(name)
        if not path.is_file():
            raise FileNotFoundError(name)
        path.unlink()
        return path.relative_to(self.root).as_posix()

    def _safe_path(self, name: str) -> Path:
        if not name:
            raise FileNotFoundError("empty")
        root = self.root.resolve()
        candidate = (root / name).resolve()
        if candidate == root or not candidate.is_relative_to(root):
            raise PermissionError(name)
        return candidate


# --------------------------------------------------------------------------
# Ollama 客户端
# --------------------------------------------------------------------------
def probe_ollama() -> dict:
    base = OLLAMA_BASE.rsplit("/v1", 1)[0]
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
        models = [m.get("name", "") for m in payload.get("models", [])]
        return {"online": True, "models": models}
    except Exception:
        return {"online": False, "models": []}


SYSTEM_PROMPT = (
    "你是一个严谨的技术资料问答助手。请只依据用户提供的「参考资料」回答问题，"
    "不要编造资料之外的内容。每个结论句末必须用方括号角标标注来源编号，"
    "例如 [1]、[2]，可同时引用多个，如 [1][3]。"
    "如果资料中没有足够信息，请明确说明无法从资料中得到答案。"
)


def build_messages(question: str, results: list[dict]) -> list[dict]:
    context_blocks = []
    for i, item in enumerate(results, start=1):
        title = item["title"] or item["doc"]
        context_blocks.append(
            f"[{i}] 来源：{item['doc']}（第 {item['start_line']}-{item['end_line']} 行）｜标题：{title}\n"
            f"{item['text']}"
        )
    context = "\n\n".join(context_blocks) if context_blocks else "（未检索到相关片段）"
    user = (
        f"参考资料：\n\n{context}\n\n"
        f"问题：{question}\n\n"
        "请用中文回答，并在引用处标注 [编号] 角标。"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def ask_ollama(
    question: str,
    results: list[dict],
    model: str,
    timeout: int,
    num_ctx: int = DEFAULT_NUM_CTX,
    temperature: float = DEFAULT_TEMPERATURE,
    top_p: float = DEFAULT_TOP_P,
) -> dict:
    payload = {
        "model": model or DEFAULT_MODEL,
        "messages": build_messages(question, results),
        "temperature": temperature,
        "top_p": top_p,
        "stream": False,
        "presence_penalty": LOCKED_PRESENCE_PENALTY,
        "options": {
            "num_ctx": num_ctx,
            "temperature": temperature,
            "top_p": top_p,
            "presence_penalty": LOCKED_PRESENCE_PENALTY,
        },
    }
    request = urllib.request.Request(
        f"{OLLAMA_BASE}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    content = body.get("choices", [{}])[0].get("message", {}).get("content", "")
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    return {"answer": content, "usage": body.get("usage", {})}


def _snippet(text: str, limit: int = 160) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    if len(flat) <= limit:
        return flat
    cut = flat[:limit]
    for sep in ("。", "；", "！", "？", ". "):
        pos = cut.rfind(sep)
        if pos > limit * 0.4:
            return cut[:pos + len(sep)].strip()
    return cut.strip() + "…"


def mock_answer(question: str, results: list[dict]) -> str:
    if not results:
        return (
            "未在本地语料中检索到与该问题相关的片段，无法生成带引用的回答。\n\n"
            "可以尝试更换关键词，或先将相关文档上传到 docs_corpus/。"
        )
    lines = [
        "（离线 Mock 模式：以下内容由检索片段自动拼接，未调用 Ollama）",
        "",
        f"针对「{question}」，共检索到 {len(results)} 个相关片段：",
        "",
    ]
    for i, item in enumerate(results, start=1):
        title = item["title"] or item["doc"]
        lines.append(
            f"[{i}] {title}（{item['doc']} 第 {item['start_line']}-{item['end_line']} 行，"
            f"得分 {item['score']:.3f}）：{_snippet(item['text'])}"
        )
    lines.append("")
    lines.append("切换到 Ollama 模式可获得基于这些片段的综合回答。")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# HTTP 服务
# --------------------------------------------------------------------------
def _as_int(value, default: int, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


def _as_float(value, default: float, low: float, high: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:  # NaN
        return default
    return max(low, min(high, number))


def _as_weights(data: dict) -> tuple[float, float]:
    w_bm25 = _as_float(data.get("w_bm25"), W_BM25, 0.0, 1.0)
    w_tfidf = _as_float(data.get("w_tfidf"), W_TFIDF, 0.0, 1.0)
    if w_bm25 <= 0 and w_tfidf <= 0:
        return W_BM25, W_TFIDF
    return w_bm25, w_tfidf


class Handler(BaseHTTPRequestHandler):
    server_version = "LocalRAG/1.0"
    protocol_version = "HTTP/1.1"

    corpus: Corpus
    ollama_timeout: int

    # ---- 基础工具 ----
    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), fmt % args))

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str) -> None:
        try:
            body = path.read_bytes()
        except OSError:
            self._send_json({"error": "静态资源缺失"}, 404)
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self.close_connection = True
            raise ValueError("Content-Length 非法") from None
        if length < 0 or length > MAX_BODY_BYTES:
            # 请求体无法安全消费，必须断开连接，避免 keep-alive 流错位
            self.close_connection = True
            raise ValueError(f"请求体超出上限 {MAX_BODY_BYTES} 字节")
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return data

    # ---- 路由 ----
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        route = parsed.path
        try:
            if route in ("/", "/index.html"):
                self._send_file(BASE_DIR / "index.html", "text/html; charset=utf-8")
            elif route == "/app.js":
                self._send_file(BASE_DIR / "app.js", "application/javascript; charset=utf-8")
            elif route == "/style.css":
                self._send_file(BASE_DIR / "style.css", "text/css; charset=utf-8")
            elif route == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif route == "/api/status":
                self._api_status()
            elif route == "/api/docs":
                self.corpus.ensure_fresh()
                self._send_json({"docs": self.corpus.docs})
            elif route == "/api/doc":
                name = parse_qs(parsed.query).get("name", [""])[0]
                self._send_json(self.corpus.doc_lines(name))
            else:
                self._send_json({"error": f"未知接口：{route}"}, 404)
        except FileNotFoundError:
            self._send_json({"error": "文档不存在"}, 404)
        except PermissionError:
            self._send_json({"error": "非法的文档路径"}, 400)
        except Exception as exc:  # noqa: BLE001
            self._send_json({"error": str(exc)}, 500)

    def do_POST(self) -> None:
        route = urlparse(self.path).path
        try:
            data = self._read_json()
            if route == "/api/search":
                self._api_search(data)
            elif route == "/api/ask":
                self._api_ask(data)
            elif route == "/api/upload":
                self._api_upload(data)
            elif route == "/api/reindex":
                self._api_reindex(data)
            else:
                self._send_json({"error": f"未知接口：{route}"}, 404)
        except (ValueError, UnicodeDecodeError) as exc:
            self._send_json({"error": f"请求格式错误：{exc}"}, 400)
        except Exception as exc:  # noqa: BLE001
            self._send_json({"error": str(exc)}, 500)

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path != "/api/docs":
                self._send_json({"error": f"未知接口：{parsed.path}"}, 404)
                return
            name = parse_qs(parsed.query).get("name", [""])[0]
            removed = self.corpus.delete_doc(name)
            self.corpus.ensure_fresh()
            self._send_json({"deleted": removed, **self.corpus.status()})
        except FileNotFoundError:
            self._send_json({"error": "文档不存在"}, 404)
        except PermissionError:
            self._send_json({"error": "非法的文档路径"}, 400)
        except Exception as exc:  # noqa: BLE001
            self._send_json({"error": str(exc)}, 500)

    # ---- 接口实现 ----
    def _api_status(self) -> None:
        payload = self.corpus.status()
        payload.update({
            "ollama_base": OLLAMA_BASE,
            "default_model": DEFAULT_MODEL,
            "locked": {"presence_penalty": LOCKED_PRESENCE_PENALTY, "num_ctx": DEFAULT_NUM_CTX},
            "defaults": {
                "num_ctx": DEFAULT_NUM_CTX,
                "temperature": DEFAULT_TEMPERATURE,
                "top_p": DEFAULT_TOP_P,
                "presence_penalty": LOCKED_PRESENCE_PENALTY,
            },
            "num_ctx_range": [MIN_NUM_CTX, MAX_NUM_CTX],
            "presets": MODEL_PRESETS,
            "ollama": probe_ollama(),
            "weights": {"bm25": W_BM25, "tfidf": W_TFIDF},
        })
        self._send_json(payload)

    def _api_search(self, data: dict) -> None:
        query = str(data.get("query", "")).strip()
        if not query:
            self._send_json({"error": "query 不能为空"}, 400)
            return
        top_k = _as_int(data.get("top_k"), DEFAULT_TOP_K, 1, 20)
        w_bm25, w_tfidf = _as_weights(data)
        self.corpus.ensure_fresh()
        started = time.perf_counter()
        results = self.corpus.index.search(query, top_k, w_bm25, w_tfidf)
        for rank, item in enumerate(results, start=1):
            item["rank"] = rank
        self._send_json({
            "query": query,
            "top_k": top_k,
            "weights": {"bm25": w_bm25, "tfidf": w_tfidf},
            "took_ms": round((time.perf_counter() - started) * 1000, 2),
            "results": results,
        })

    def _api_ask(self, data: dict) -> None:
        question = str(data.get("question", "")).strip()
        if not question:
            self._send_json({"error": "question 不能为空"}, 400)
            return
        top_k = _as_int(data.get("top_k"), DEFAULT_TOP_K, 1, 20)
        mode = str(data.get("mode", "ollama")).lower()
        model = str(data.get("model") or DEFAULT_MODEL).strip()
        num_ctx = _as_int(data.get("num_ctx"), DEFAULT_NUM_CTX, MIN_NUM_CTX, MAX_NUM_CTX)
        temperature = _as_float(data.get("temperature"), DEFAULT_TEMPERATURE, 0.0, 2.0)
        top_p = _as_float(data.get("top_p"), DEFAULT_TOP_P, 0.0, 1.0)
        w_bm25, w_tfidf = _as_weights(data)

        self.corpus.ensure_fresh()
        started = time.perf_counter()
        results = self.corpus.index.search(question, top_k, w_bm25, w_tfidf)
        citations = [dict(item, index=i) for i, item in enumerate(results, start=1)]

        if mode == "mock":
            answer = mock_answer(question, citations)
            usage = {}
        else:
            try:
                reply = ask_ollama(
                    question, citations, model, self.ollama_timeout,
                    num_ctx=num_ctx, temperature=temperature, top_p=top_p,
                )
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:400]
                self._send_json({
                    "error": f"Ollama 返回 HTTP {exc.code}：{detail}",
                    "hint": "可切换到离线 Mock 模式验证检索与溯源链路",
                }, 502)
                return
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                self._send_json({
                    "error": f"无法连接本机 Ollama（{OLLAMA_BASE}）：{exc}",
                    "hint": "请确认已执行 `ollama serve`，或切换到离线 Mock 模式",
                }, 502)
                return
            answer = reply["answer"] or "（模型未返回内容）"
            usage = reply["usage"]

        self._send_json({
            "question": question,
            "mode": mode if mode in ("mock", "ollama") else "ollama",
            "model": None if mode == "mock" else model,
            "answer": answer,
            "citations": citations,
            "usage": usage,
            "top_k": top_k,
            "chunk_size": self.corpus.chunk_size,
            "weights": {"bm25": w_bm25, "tfidf": w_tfidf},
            "params": {
                "num_ctx": num_ctx,
                "temperature": temperature,
                "top_p": top_p,
                "presence_penalty": LOCKED_PRESENCE_PENALTY,
            },
            "took_ms": round((time.perf_counter() - started) * 1000, 2),
        })

    def _api_upload(self, data: dict) -> None:
        files = data.get("files")
        if isinstance(files, list):
            results = []
            for item in files:
                if not isinstance(item, dict):
                    results.append({"filename": "", "ok": False, "error": "条目必须是 JSON 对象"})
                    continue
                filename = str(item.get("filename", ""))
                try:
                    results.append(self._store_doc(filename, item.get("content")))
                except (ValueError, OSError) as exc:
                    results.append({"filename": filename, "ok": False, "error": str(exc)})
            self.corpus.ensure_fresh()
            self._send_json({"results": results, **self.corpus.status()})
            return

        content = data.get("content")
        if not isinstance(content, str) or not content.strip():
            self._send_json({"error": "文件内容为空"}, 400)
            return
        result = self.corpus.write_doc(str(data.get("filename", "")), content)
        self.corpus.ensure_fresh()
        self._send_json({"uploaded": result, **self.corpus.status()})

    def _store_doc(self, filename: str, content) -> dict:
        if not isinstance(content, str) or not content.strip():
            raise ValueError("文件内容为空")
        result = self.corpus.write_doc(filename, content)
        return {"filename": filename, "ok": True, **result}

    def _api_reindex(self, data: dict) -> None:
        chunk_size = _as_int(data.get("chunk_size"), self.corpus.chunk_size, 100, 5000)
        self.corpus.set_chunk_size(chunk_size)
        self._send_json(self.corpus.status())


def main() -> int:
    parser = argparse.ArgumentParser(description="本地轻量 RAG 检索与 Ollama 问答工作台")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--corpus", default=CORPUS_DIRNAME)
    parser.add_argument("--ollama-timeout", type=int, default=DEFAULT_OLLAMA_TIMEOUT)
    args = parser.parse_args()

    corpus_root = Path(args.corpus)
    if not corpus_root.is_absolute():
        corpus_root = BASE_DIR / corpus_root
    corpus_root.mkdir(parents=True, exist_ok=True)

    Handler.corpus = Corpus(corpus_root, max(100, min(5000, args.chunk_size)))
    Handler.ollama_timeout = args.ollama_timeout
    Handler.corpus.ensure_fresh()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"语料目录：{corpus_root}")
    print(f"已加载文档 {len(Handler.corpus.docs)} 份，片段 {Handler.corpus.index.n} 个")
    print(f"访问工作台： http://{args.host}:{args.port}/")
    print(f"Ollama 端点：{OLLAMA_BASE}（默认模型 {DEFAULT_MODEL}）")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
