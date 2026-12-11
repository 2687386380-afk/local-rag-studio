# -*- coding: utf-8 -*-
"""本地 RAG 工作台单元测试：分词、分块、混合检索排序、边界输入与本地 HTTP API。

运行：
  C:\\msys64\\ucrt64\\bin\\python.exe -m unittest discover -s tests -v
"""

from __future__ import annotations

import html
import http.client
import json
import re
import sys
import tempfile
import threading
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import server  # noqa: E402


ALPHA_MD = """# 检索系统说明

## 分块策略

结构感知分块会识别标题与段落，把长文档切成语义完整的小片段，并记录行号区间。

### 检索打分

混合检索将 BM25 与 TF-IDF 加权融合，标题词项获得额外加权。
"""

BETA_TXT = """分布式批处理流水线
====================================

一、任务重试
------------------------------------

批处理流水线在作业失败时自动重试，并将日志写入审计存储。

二、可观测性
------------------------------------

batch pipeline exports latency metrics for every retry attempt.
"""


# --------------------------------------------------------------------------
# 分词
# --------------------------------------------------------------------------
class TokenizeTests(unittest.TestCase):
    def test_chinese_bigrams(self):
        self.assertEqual(server.tokenize("中文检索"), ["中文", "文检", "检索"])

    def test_mixed_text(self):
        tokens = server.tokenize("RAG 检索增强, 使用 BM25 打分！")
        for expected in ("rag", "检索", "索增", "增强", "使用", "bm25", "打分"):
            self.assertIn(expected, tokens)

    def test_empty_and_punctuation(self):
        self.assertEqual(server.tokenize(""), [])
        self.assertEqual(server.tokenize("！！？。，；、  \n"), [])

    def test_latin_stopwords_and_single_chars(self):
        self.assertEqual(server.tokenize("the a of"), [])
        self.assertEqual(server.tokenize("a 的 b"), [])
        self.assertNotIn("的", server.tokenize("的"))

    def test_numbers_and_compound_identifiers(self):
        tokens = server.tokenize("num_ctx 32768 bm25")
        self.assertIn("num_ctx", tokens)
        self.assertIn("32768", tokens)
        self.assertIn("bm25", tokens)

    def test_query_phrases(self):
        phrases = server.query_phrases("分块策略 BM25 的")
        self.assertIn("分块策略", phrases)
        self.assertIn("bm25", phrases)
        self.assertNotIn("的", phrases)
        self.assertEqual(len(phrases), len(set(phrases)))


# --------------------------------------------------------------------------
# 分块
# --------------------------------------------------------------------------
class ChunkingTests(unittest.TestCase):
    def test_markdown_heading_path(self):
        text = "# 主题\n\n## 小节\n\n第一段内容。\n\n第二段内容。"
        chunks = server.chunk_document(text, 600)
        self.assertEqual(len(chunks), 1)
        self.assertIn("主题 / 小节", chunks[0]["title"])
        self.assertIn("第一段内容", chunks[0]["text"])
        self.assertEqual(chunks[0]["start"], 1)

    def test_underline_headings(self):
        text = "总标题\n====\n\n正文内容。\n\n小节\n----\n\n小节正文。"
        chunks = server.chunk_document(text, 600)
        titles = [chunk["title"] for chunk in chunks]
        self.assertIn("总标题 / 小节", titles)

    def test_long_paragraph_split_respects_chunk_size(self):
        sentence = "这是一句用于测试分块边界的中文句子。"  # 18 字符
        chunks = server.chunk_document(sentence * 30, 100)
        self.assertGreater(len(chunks), 1)
        self.assertLessEqual(len(chunks), 8)
        for chunk in chunks:
            self.assertLessEqual(len(chunk["text"]), 100)
            self.assertEqual(chunk["start"], 1)

    def test_empty_and_heading_only_documents(self):
        self.assertEqual(server.chunk_document("", 600), [])
        self.assertEqual(server.chunk_document("   \n\n  \n", 600), [])
        self.assertEqual(server.chunk_document("# 只有标题\n", 600), [])

    def test_mixed_language_single_chunk(self):
        text = "RAG 检索增强生成 pipeline 包含 chunking 与 retrieval 两个阶段。"
        chunks = server.chunk_document(text, 600)
        self.assertEqual(len(chunks), 1)
        self.assertIn("retrieval", chunks[0]["text"])

    def test_zero_chunk_size_does_not_hang(self):
        chunks = server.chunk_document("一段用于边界测试的短文本。", 0)
        self.assertTrue(chunks)
        self.assertTrue(all(len(chunk["text"]) <= 1 for chunk in chunks))


# --------------------------------------------------------------------------
# 混合检索排序
# --------------------------------------------------------------------------
class IndexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chunks = [
            {"doc": "a.md", "title": "分块 专题", "start": 1, "end": 3,
             "text": "分块策略需要平衡语义完整与上下文长度，结构感知分块会优先识别标题与段落。"},
            {"doc": "b.md", "title": "烹饪", "start": 1, "end": 3,
             "text": "番茄炒蛋需要先把鸡蛋打散，再与番茄一同翻炒。"},
            {"doc": "c.md", "title": "Scoring", "start": 1, "end": 3,
             "text": "BM25 and TF-IDF are sparse retrieval scoring functions."},
        ]
        cls.index = server.HybridIndex(cls.chunks)

    def test_chinese_query_ranking(self):
        results = self.index.search("分块策略", 3)
        self.assertTrue(results)
        self.assertEqual(results[0]["doc"], "a.md")
        self.assertIn("分块策略", results[0]["highlights"])
        self.assertIn("分块策略", results[0]["matched_terms"])

    def test_english_query_ranking(self):
        results = self.index.search("sparse retrieval scoring", 3)
        self.assertEqual(results[0]["doc"], "c.md")

    def test_mixed_language_query(self):
        results = self.index.search("BM25 分块", 3)
        docs = [item["doc"] for item in results]
        self.assertIn("a.md", docs)
        self.assertIn("c.md", docs)
        self.assertNotIn("b.md", docs)
        scores = [item["score"] for item in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_heading_boost(self):
        chunks = [
            {"doc": "head.md", "title": "quantum 专题", "start": 1, "end": 1,
             "text": "普通正文，只讨论无关内容。"},
            {"doc": "body.md", "title": "杂项", "start": 1, "end": 1,
             "text": "quantum 出现在正文，其余都是填充文字。"},
        ]
        results = server.HybridIndex(chunks).search("quantum", 2)
        self.assertEqual(results[0]["doc"], "head.md")

    def test_empty_query_and_punctuation(self):
        self.assertEqual(self.index.search("", 5), [])
        self.assertEqual(self.index.search(" \n\t ", 5), [])
        self.assertEqual(self.index.search("！！？。，；", 5), [])

    def test_no_hit_query(self):
        self.assertEqual(self.index.search("量子纠缠完全不存在xyzzy", 5), [])

    def test_empty_corpus_does_not_crash(self):
        index = server.HybridIndex([])
        self.assertEqual(index.search("任意查询", 5), [])
        self.assertEqual(index.n, 0)

    def test_top_k_boundary(self):
        self.assertEqual(len(self.index.search("分块", 0)), 1)
        self.assertLessEqual(len(self.index.search("分块", 2)), 2)
        self.assertLessEqual(len(self.index.search("分块", 999)), len(self.chunks))

    def test_zero_weights_fallback(self):
        results = self.index.search("分块", 3, w_bm25=0, w_tfidf=0)
        self.assertTrue(results)
        self.assertGreater(results[0]["score"], 0)

    def test_pure_weight_modes(self):
        bm25_only = self.index.search("分块", 3, w_bm25=1, w_tfidf=0)
        tfidf_only = self.index.search("分块", 3, w_bm25=0, w_tfidf=1)
        self.assertTrue(bm25_only)
        self.assertTrue(tfidf_only)
        self.assertEqual(bm25_only[0]["doc"], "a.md")
        self.assertEqual(tfidf_only[0]["doc"], "a.md")


# --------------------------------------------------------------------------
# 语料管理
# --------------------------------------------------------------------------
class CorpusTests(unittest.TestCase):
    def test_write_refresh_delete_cycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = server.Corpus(Path(tmp), 600)
            self.assertEqual(corpus.status()["doc_count"], 0)

            result = corpus.write_doc("notes.md", "# 笔记\n\n唯一标记词 zeno 与检索。")
            self.assertFalse(result["replaced"])
            self.assertTrue((Path(tmp) / "notes.md").is_file())

            status = corpus.status()
            self.assertEqual(status["doc_count"], 1)
            self.assertGreaterEqual(status["chunk_count"], 1)

            hits = corpus.index.search("zeno", 5)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["doc"], "notes.md")

            replaced = corpus.write_doc("notes.md", "# 笔记\n\n更新后的 zeno 内容。")
            self.assertTrue(replaced["replaced"])

            removed = corpus.delete_doc("notes.md")
            self.assertEqual(removed, "notes.md")
            self.assertEqual(corpus.status()["doc_count"], 0)

    def test_write_doc_rejects_bad_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = server.Corpus(Path(tmp), 600)
            with self.assertRaises(ValueError):
                corpus.write_doc("bad.pdf", "x")
            with self.assertRaises(ValueError):
                corpus.write_doc("", "x")
            sanitized = corpus.write_doc("../../weird name?.md", "# 路径清洗\n\n正文。")
            self.assertEqual(sanitized["name"], "weird name_.md")

    def test_path_traversal_and_missing_docs(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = server.Corpus(Path(tmp), 600)
            with self.assertRaises(PermissionError):
                corpus.delete_doc("../escape.md")
            with self.assertRaises(FileNotFoundError):
                corpus.doc_lines("")
            with self.assertRaises(FileNotFoundError):
                corpus.delete_doc("missing.md")

    def test_missing_corpus_dir_is_stable(self):
        with tempfile.TemporaryDirectory() as tmp:
            corpus = server.Corpus(Path(tmp) / "not-exist", 600)
            status = corpus.status()
            self.assertEqual(status["doc_count"], 0)
            self.assertEqual(status["chunk_count"], 0)
            self.assertEqual(corpus.index.search("任意内容", 5), [])

    def test_read_text_encoding_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gbk.txt"
            path.write_bytes("中文编码回退".encode("gb18030"))
            self.assertEqual(server.read_text(path), "中文编码回退")


# --------------------------------------------------------------------------
# 本地临时端口 HTTP API
# --------------------------------------------------------------------------
class HttpApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        (root / "alpha.md").write_text(ALPHA_MD, encoding="utf-8")
        (root / "beta.txt").write_text(BETA_TXT, encoding="utf-8")

        cls.corpus = server.Corpus(root, 600)
        cls.corpus.ensure_fresh()

        def quiet_log(self, fmt, *args):
            pass

        handler = type("TestingHandler", (server.Handler,), {
            "corpus": cls.corpus,
            "ollama_timeout": 5,
            "log_message": quiet_log,
        })
        cls.httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(
            target=cls.httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(5)
        cls.tmp.cleanup()

    def request(self, method: str, path: str, payload=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            body = None
            headers = {}
            if payload is not None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                headers["Content-Type"] = "application/json"
            connection.request(method, path, body=body, headers=headers)
            response = connection.getresponse()
            raw = response.read()
            return response.status, {k.lower(): v for k, v in response.getheaders()}, raw
        finally:
            connection.close()

    def request_json(self, method: str, path: str, payload=None):
        status, headers, raw = self.request(method, path, payload)
        data = json.loads(raw.decode("utf-8")) if raw else {}
        return status, headers, data

    def test_status_api(self):
        with mock.patch.object(server, "probe_ollama",
                               return_value={"online": False, "models": []}):
            status, headers, data = self.request_json("GET", "/api/status")
        self.assertEqual(status, 200)
        self.assertIn("application/json", headers["content-type"])
        self.assertEqual(data["doc_count"], 2)
        self.assertGreaterEqual(data["chunk_count"], 2)
        self.assertEqual(data["corpus_dir"], self.corpus.root.name)
        self.assertEqual(data["chunk_size"], 600)
        self.assertIn("qwen3.5:9b", data["presets"])
        self.assertFalse(data["ollama"]["online"])
        self.assertEqual(data["weights"], {"bm25": server.W_BM25, "tfidf": server.W_TFIDF})

    def test_docs_list_api(self):
        status, _headers, data = self.request_json("GET", "/api/docs")
        self.assertEqual(status, 200)
        names = {doc["name"] for doc in data["docs"]}
        self.assertTrue({"alpha.md", "beta.txt"} <= names)
        for doc in data["docs"]:
            self.assertGreaterEqual(doc["chunks"], 1)
            self.assertGreaterEqual(doc["lines"], 1)

    def test_doc_content_api(self):
        status, _headers, data = self.request_json("GET", "/api/doc?name=alpha.md")
        self.assertEqual(status, 200)
        self.assertEqual(data["name"], "alpha.md")
        self.assertTrue(any("分块策略" in line for line in data["lines"]))
        self.assertGreaterEqual(data["total_lines"], len(data["lines"]))

        status, _headers, _data = self.request_json("GET", "/api/doc?name=missing.md")
        self.assertEqual(status, 404)
        status, _headers, _data = self.request_json("GET", "/api/doc?name=../outside.md")
        self.assertEqual(status, 400)
        status, _headers, _data = self.request_json("GET", "/api/doc?name=")
        self.assertEqual(status, 404)

    def test_search_api(self):
        status, _headers, data = self.request_json(
            "POST", "/api/search", {"query": "分块策略", "top_k": 3})
        self.assertEqual(status, 200)
        self.assertTrue(data["results"])
        self.assertLessEqual(len(data["results"]), 3)
        self.assertIsInstance(data["took_ms"], (int, float))
        self.assertGreaterEqual(data["took_ms"], 0)
        self.assertEqual(data["weights"], {"bm25": server.W_BM25, "tfidf": server.W_TFIDF})

        top = data["results"][0]
        self.assertEqual(top["rank"], 1)
        self.assertEqual(top["doc"], "alpha.md")
        self.assertTrue(any("分块" in term for term in top["highlights"]))

        scores = [item["score"] for item in data["results"]]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_search_english_query(self):
        status, _headers, data = self.request_json(
            "POST", "/api/search", {"query": "pipeline retry", "top_k": 2})
        self.assertEqual(status, 200)
        self.assertEqual(data["results"][0]["doc"], "beta.txt")

    def test_search_boundary_inputs(self):
        status, _headers, data = self.request_json("POST", "/api/search", {"query": ""})
        self.assertEqual(status, 400)
        self.assertIn("error", data)

        status, _headers, data = self.request_json(
            "POST", "/api/search", {"query": "？？！！。。", "top_k": 3})
        self.assertEqual(status, 200)
        self.assertEqual(data["results"], [])

        status, _headers, data = self.request_json(
            "POST", "/api/search", {"query": "完全不存在的关键词xyzzy"})
        self.assertEqual(status, 200)
        self.assertEqual(data["results"], [])

        status, _headers, data = self.request_json(
            "POST", "/api/search", {"query": "分块", "top_k": 999})
        self.assertEqual(status, 200)
        self.assertEqual(data["top_k"], 20)

        status, _headers, data = self.request_json(
            "POST", "/api/search", {"query": "分块", "w_bm25": 0, "w_tfidf": 0})
        self.assertEqual(status, 200)
        self.assertTrue(data["results"])
        self.assertEqual(data["weights"], {"bm25": server.W_BM25, "tfidf": server.W_TFIDF})

    def test_ask_mock_api(self):
        status, _headers, data = self.request_json("POST", "/api/ask", {
            "question": "分块策略有什么要点？", "mode": "mock", "top_k": 3,
        })
        self.assertEqual(status, 200)
        self.assertEqual(data["mode"], "mock")
        self.assertIsNone(data["model"])
        self.assertTrue(data["citations"])
        self.assertIn("[1]", data["answer"])
        self.assertEqual(data["citations"][0]["index"], 1)
        self.assertEqual(data["chunk_size"], 600)
        self.assertGreaterEqual(data["took_ms"], 0)

    def test_ask_validation(self):
        status, _headers, data = self.request_json("POST", "/api/ask", {"question": "   "})
        self.assertEqual(status, 400)
        self.assertIn("error", data)

    def test_upload_single_and_batch(self):
        status, _headers, data = self.request_json("POST", "/api/upload", {
            "filename": "gamma.md",
            "content": "# 临时文档\n\n唯一标记词 zephyrine 用于上传测试。",
        })
        self.assertEqual(status, 200)
        self.assertEqual(data["uploaded"]["name"], "gamma.md")
        self.assertFalse(data["uploaded"]["replaced"])
        self.assertGreaterEqual(data["doc_count"], 3)

        status, _headers, data = self.request_json(
            "POST", "/api/search", {"query": "zephyrine"})
        self.assertEqual(data["results"][0]["doc"], "gamma.md")

        status, _headers, data = self.request_json("POST", "/api/upload", {"files": [
            {"filename": "delta.txt", "content": "delta 批次上传内容。"},
            {"filename": "bad.pdf", "content": "x"},
        ]})
        self.assertEqual(status, 200)
        outcomes = {item["filename"]: item for item in data["results"]}
        self.assertTrue(outcomes["delta.txt"]["ok"])
        self.assertFalse(outcomes["bad.pdf"]["ok"])
        self.assertIn("仅支持", outcomes["bad.pdf"]["error"])

        for name in ("gamma.md", "delta.txt"):
            status, _headers, data = self.request_json("DELETE", f"/api/docs?name={name}")
            self.assertEqual(status, 200)
            self.assertEqual(data["deleted"], name)

    def test_delete_missing_doc(self):
        status, _headers, data = self.request_json("DELETE", "/api/docs?name=missing.md")
        self.assertEqual(status, 404)
        status, _headers, data = self.request_json("DELETE", "/api/docs?name=../evil.md")
        self.assertEqual(status, 400)

    def test_reindex_api(self):
        status, _headers, data = self.request_json("POST", "/api/reindex", {"chunk_size": 200})
        self.assertEqual(status, 200)
        self.assertEqual(data["chunk_size"], 200)
        self.assertGreaterEqual(data["chunk_count"], data["doc_count"])

        status, _headers, data = self.request_json("POST", "/api/reindex", {"chunk_size": 10})
        self.assertEqual(status, 200)
        self.assertEqual(data["chunk_size"], 100)

        self.request_json("POST", "/api/reindex", {"chunk_size": 600})

    def test_static_assets(self):
        status, headers, raw = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers["content-type"])
        self.assertIn("本地 RAG".encode("utf-8"), raw)

        status, headers, _raw = self.request("GET", "/app.js")
        self.assertEqual(status, 200)
        self.assertIn("javascript", headers["content-type"])

        status, headers, _raw = self.request("GET", "/style.css")
        self.assertEqual(status, 200)
        self.assertIn("text/css", headers["content-type"])

        status, _headers, _raw = self.request("GET", "/favicon.ico")
        self.assertEqual(status, 204)

    def test_unknown_routes_and_bad_json(self):
        status, _headers, _data = self.request_json("GET", "/api/nope")
        self.assertEqual(status, 404)
        status, _headers, _data = self.request_json("POST", "/api/nope", {})
        self.assertEqual(status, 404)

        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            connection.request(
                "POST", "/api/search", body=b"not-json",
                headers={"Content-Type": "application/json"})
            response = connection.getresponse()
            raw = response.read()
        finally:
            connection.close()
        self.assertEqual(response.status, 400)
        self.assertIn("error", json.loads(raw.decode("utf-8")))


# --------------------------------------------------------------------------
# 前端静态契约辅助：JS 词法扫描（识别字符串 / 注释 / 正则字面量）
# --------------------------------------------------------------------------
_REGEX_PREFIX = set("({[,;:=!&|?+-*%~<>")
_REGEX_KEYWORDS = {"return", "typeof", "case", "in", "of", "delete", "void", "instanceof"}


def scan_js(source: str) -> list[tuple[str, int, int]]:
    """把 JS 源码切成 (kind, start, end)，kind ∈ code / string / comment / regex。

    仅用于静态校验：括号配平、语句边界与转义约束，不追求完整语法树。
    """
    tokens: list[tuple[str, int, int]] = []
    index = 0
    length = len(source)
    previous = ""  # 上一个有效代码字符，用于区分正则与除号
    while index < length:
        char = source[index]
        following = source[index + 1] if index + 1 < length else ""

        if char == "/" and following == "/":
            end = source.find("\n", index)
            end = length if end == -1 else end
            tokens.append(("comment", index, end))
            index = end
            continue

        if char == "/" and following == "*":
            end = source.find("*/", index + 2)
            if end == -1:
                raise AssertionError("JS 存在未闭合的块注释")
            tokens.append(("comment", index, end + 2))
            index = end + 2
            continue

        if char in "'\"":
            cursor = index + 1
            while cursor < length:
                if source[cursor] == "\\":
                    cursor += 2
                    continue
                if source[cursor] == char:
                    break
                cursor += 1
            if cursor >= length:
                raise AssertionError("JS 存在未闭合的字符串")
            tokens.append(("string", index, cursor + 1))
            previous = char
            index = cursor + 1
            continue

        if char == "`":
            cursor = index + 1
            depth = 0
            while cursor < length:
                current = source[cursor]
                if current == "\\":
                    cursor += 2
                    continue
                if depth == 0 and current == "`":
                    break
                if depth == 0 and current == "$" and source[cursor + 1:cursor + 2] == "{":
                    depth = 1
                    cursor += 2
                    continue
                if depth:
                    if current == "{":
                        depth += 1
                    elif current == "}":
                        depth -= 1
                cursor += 1
            if cursor >= length:
                raise AssertionError("JS 存在未闭合的模板字符串")
            tokens.append(("string", index, cursor + 1))
            previous = "`"
            index = cursor + 1
            continue

        if char == "/" and (previous == "" or previous in _REGEX_PREFIX):
            cursor = index + 1
            in_class = False
            closed = False
            while cursor < length:
                current = source[cursor]
                if current == "\\":
                    cursor += 2
                    continue
                if current == "\n":
                    break
                if in_class:
                    if current == "]":
                        in_class = False
                elif current == "[":
                    in_class = True
                elif current == "/":
                    closed = True
                    cursor += 1
                    break
                cursor += 1
            if not closed:
                raise AssertionError("JS 存在未闭合的正则字面量")
            while cursor < length and source[cursor].isalpha():
                cursor += 1
            tokens.append(("regex", index, cursor))
            previous = "/"
            index = cursor
            continue

        tokens.append(("code", index, index + 1))
        if not char.isspace():
            previous = char
        index += 1
    return tokens


def mask_js(source: str) -> str:
    """把字符串 / 注释 / 正则字面量替换为等长空白，便于做结构化检索。"""
    chars = list(source)
    for kind, start, end in scan_js(source):
        if kind == "code":
            continue
        for position in range(start, end):
            if chars[position] != "\n":
                chars[position] = " "
    return "".join(chars)


def statement_end(masked: str, start: int) -> int:
    """从 start 起找到深度为 0 的第一个分号位置。"""
    depth = 0
    for index in range(start, len(masked)):
        char = masked[index]
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == ";" and depth == 0:
            return index
    return len(masked)


def css_block(text: str, header: str) -> str:
    """返回 header 之后第一个花括号块的内部内容（按配平截取）。"""
    match = re.search(header, text)
    if not match:
        raise AssertionError(f"未找到 CSS 块：{header}")
    start = text.index("{", match.end() - 1)
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:index]
    raise AssertionError(f"CSS 块未闭合：{header}")


def template_expressions(text: str) -> list[str]:
    """提取模板字符串中的 ${...} 插值表达式（按花括号配平）。"""
    expressions: list[str] = []
    index = 0
    while True:
        start = text.find("${", index)
        if start == -1:
            return expressions
        depth = 1
        cursor = start + 2
        while cursor < len(text) and depth:
            if text[cursor] == "{":
                depth += 1
            elif text[cursor] == "}":
                depth -= 1
                if depth == 0:
                    break
            cursor += 1
        expressions.append(text[start + 2:cursor])
        index = cursor + 1


def css_variables(block: str) -> dict[str, str]:
    """把一个 CSS 块解析成 {变量名: 原始值}。"""
    return {name: value.strip() for name, value in re.findall(r"(--[\w-]+)\s*:\s*([^;]+);", block)}


def relative_luminance(color: str) -> float:
    digits = color.lstrip("#")
    if len(digits) == 3:
        digits = "".join(ch * 2 for ch in digits)
    channels = []
    for offset in (0, 2, 4):
        channel = int(digits[offset:offset + 2], 16) / 255
        channels.append(channel / 12.92 if channel <= 0.03928 else ((channel + 0.055) / 1.055) ** 2.4)
    red, green, blue = channels
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast_ratio(first: str, second: str) -> float:
    """WCAG 对比度：用于杜绝深色模式下的白底白字 / 黑底黑字。"""
    lighter, darker = sorted((relative_luminance(first), relative_luminance(second)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


# --------------------------------------------------------------------------
# 前端静态契约（弥补一轮未覆盖的 HTML / JS / CSS 静态检查）
# --------------------------------------------------------------------------
class FrontendContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (ROOT / "index.html").read_text(encoding="utf-8")
        cls.js = (ROOT / "app.js").read_text(encoding="utf-8")
        cls.css = (ROOT / "style.css").read_text(encoding="utf-8")

    def test_html_ids_match_js_bindings(self):
        ids = re.findall(r'\bid\s*=\s*"([^"]+)"', self.html)
        self.assertEqual(len(ids), len(set(ids)), "index.html 存在重复 id")
        available = set(ids)

        referenced = set(re.findall(r"\$\(\s*'([^']+)'\s*\)", self.js))
        referenced |= set(re.findall(r"getElementById\(\s*['\"]([^'\"]+)['\"]\s*\)", self.js))
        referenced |= set(re.findall(r"closest\(\s*'#([\w-]+)'", self.js))
        self.assertGreater(len(referenced), 30, "app.js 的 id 绑定解析异常")
        self.assertEqual(sorted(referenced - available), [], "app.js 引用了 HTML 中不存在的 id")

    def test_no_external_cdn_or_remote_assets(self):
        for name, text in (("index.html", self.html), ("style.css", self.css), ("app.js", self.js)):
            with self.subTest(file=name):
                self.assertIsNone(re.search(r"https?://", text), f"{name} 出现外部 URL")
                self.assertNotIn("//cdn", text.lower())
        self.assertNotIn("@import", self.css)
        self.assertNotIn("url(", self.css)

        assets = re.findall(r'<(?:script|link)\b[^>]*\b(?:src|href)\s*=\s*"([^"]+)"', self.html)
        self.assertEqual(sorted(assets), ["app.js", "style.css"], "只允许本地静态资源")

    def test_css_braces_balanced_and_theme_variables_complete(self):
        no_comments = re.sub(r"/\*.*?\*/", "", self.css, flags=re.S)
        masked = re.sub(r'"[^"\n]*"|\'[^\'\n]*\'', " ", no_comments)
        self.assertEqual(masked.count("{"), masked.count("}"), "CSS 花括号不配平")
        self.assertGreater(masked.count("{"), 30)

        root_vars = set(re.findall(r"(--[\w-]+)\s*:", css_block(no_comments, r":root\s*\{")))
        light_vars = set(re.findall(
            r"(--[\w-]+)\s*:", css_block(no_comments, r'html\[data-theme="light"\]\s*\{')))
        self.assertGreater(len(root_vars), 15)
        self.assertEqual(sorted(light_vars - root_vars), [], "浅色主题定义了深色没有的变量")
        # 版式与字体变量与主题无关，允许只在 :root 中声明
        theme_agnostic = {"--radius", "--font", "--mono"}
        self.assertEqual(
            sorted(root_vars - light_vars - theme_agnostic), [],
            "浅色主题缺少深色主题已定义的变量",
        )

        used = set(re.findall(r"var\(\s*(--[\w-]+)", no_comments))
        self.assertTrue(used)
        self.assertEqual(sorted(used - root_vars), [], "CSS 使用了未定义的变量")

    def test_js_brackets_and_literals_balanced(self):
        masked = mask_js(self.js)
        stack: list[str] = []
        pairs = {")": "(", "]": "[", "}": "{"}
        for kind, start, end in scan_js(self.js):
            if kind != "code":
                continue
            for char in self.js[start:end]:
                if char in "([{":
                    stack.append(char)
                elif char in ")]}":
                    self.assertTrue(stack, f"JS 出现多余的右括号 {char}")
                    self.assertEqual(stack.pop(), pairs[char], f"JS 括号类型不匹配：{char}")
        self.assertEqual(stack, [], "JS 存在未闭合的括号")
        self.assertTrue(self.js.startswith("'use strict';"))
        self.assertEqual(masked.count("`") % 2, 0)

    def test_innerhtml_sinks_are_escaped(self):
        masked = mask_js(self.js)
        sinks = list(re.finditer(r"\.innerHTML\s*=", masked))
        self.assertGreaterEqual(len(sinks), 8, "innerHTML 汇聚点数量异常")
        for sink in sinks:
            end = statement_end(masked, sink.end())
            rhs = self.js[sink.end():end]
            if "${" not in rhs or "esc(" in rhs or "markTerms(" in rhs:
                continue
            # 只允许插值「已在别处转义好的变量」，且必须能证明其赋值语句经过转义
            for expression in template_expressions(rhs):
                name = expression.strip()
                with self.subTest(sink=name):
                    self.assertRegex(name, r"^[A-Za-z_$][\w$]*$", "innerHTML 拼接了未转义的表达式")
                    guard = re.search(rf"(?:const|let|var)\s+{re.escape(name)}\s*=", masked)
                    self.assertIsNotNone(guard, f"未找到 {name} 的赋值语句")
                    assign = self.js[guard.end():statement_end(masked, guard.end())]
                    self.assertTrue(
                        "esc(" in assign or "markTerms(" in assign,
                        f"{name} 未经转义就拼接进 innerHTML",
                    )

        # 转义函数本身与高亮函数必须覆盖 HTML 关键字符
        esc_line = re.search(r"const ESCAPES = \{[^}]*\}", self.js)
        self.assertIsNotNone(esc_line)
        for char in ("&", "<", ">", '"', "'"):
            self.assertIn(char, esc_line.group(0))
        self.assertIn("esc(part)", self.js, "markTerms 必须转义切分后的片段")
        # 模型输出走 DOM 文本节点，不经过 innerHTML
        self.assertNotIn("$('answer').innerHTML", self.js)
        self.assertIn("createTextNode", self.js)
        for forbidden in ("eval(", "new Function(", "document.write(", "insertAdjacentHTML", ".outerHTML"):
            self.assertNotIn(forbidden, masked, f"app.js 不应使用危险汇聚点 {forbidden}")

    def test_keyboard_shortcuts_and_a11y_contract(self):
        self.assertIn("event.key === '/'", self.js)
        self.assertIn("event.key === 'Escape'", self.js)
        self.assertIn('aria-expanded', self.js)
        self.assertIn('<kbd>/</kbd>', self.html)
        self.assertIn('role="status"', self.html)
        self.assertIn('aria-live="polite"', self.html)

    def test_responsive_breakpoint_stacks_three_columns(self):
        self.assertNotIn("@media (max-width: 760px)", self.css)
        block = css_block(self.css, r"@media \(max-width: 768px\)\s*\{")
        for selector in (".col-config", ".col-main", ".col-doc"):
            self.assertIn(selector, block)
        self.assertIn("span 12", block)

        # 媒体查询必须位于其覆盖的基础规则之后，否则同特异度下会被基础规则压回去
        for selector in (".panel {", ".doc-panel {", ".chart-row {", ".toast {"):
            with self.subTest(selector=selector):
                self.assertGreater(
                    self.css.index("@media (max-width: 768px)"),
                    self.css.index(selector),
                    f"768px 断点早于基础规则 {selector}",
                )

    def test_no_hardcoded_user_paths(self):
        pattern = re.compile(r"[A-Za-z]:[\\/]+Users", re.IGNORECASE)
        for name in ("index.html", "app.js", "style.css", "server.py", "tests/test_rag.py", "README.md"):
            path = ROOT / name
            if not path.exists():
                continue
            with self.subTest(file=name):
                self.assertIsNone(pattern.search(path.read_text(encoding="utf-8")))

    def test_no_third_party_dependencies(self):
        for name in ("requirements.txt", "package.json", "package-lock.json",
                     "pyproject.toml", "node_modules", "yarn.lock"):
            self.assertFalse((ROOT / name).exists(), f"项目不应包含 {name}")

        stdlib = getattr(sys, "stdlib_module_names", None)
        if stdlib is None:
            self.skipTest("当前解释器不支持 sys.stdlib_module_names")
        local_modules = {"server"}
        for name in ("server.py", "tests/test_rag.py"):
            text = (ROOT / name).read_text(encoding="utf-8")
            modules = set(re.findall(r"^\s*(?:import|from)\s+([A-Za-z_]\w*)", text, re.M))
            self.assertTrue(modules)
            self.assertEqual(
                sorted(modules - set(stdlib) - local_modules), [],
                f"{name} 引入了第三方模块",
            )


# --------------------------------------------------------------------------
# 体验升级契约：内联 Favicon、引用溯源、研究笔记导出、并排对比、深色模式
# --------------------------------------------------------------------------
class ExperienceUpgradeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = (ROOT / "index.html").read_text(encoding="utf-8")
        cls.script = (ROOT / "app.js").read_text(encoding="utf-8")
        cls.style = (ROOT / "style.css").read_text(encoding="utf-8")
        cls.backend = (ROOT / "server.py").read_text(encoding="utf-8")
        head = re.search(r"<head>(.*?)</head>", cls.page, re.S)
        if head is None:
            raise AssertionError("index.html 缺少 <head>")
        cls.head = head.group(1)

    # ---- Favicon ----
    def test_favicon_is_inline_svg_data_uri(self):
        match = re.search(r"<link\b[^>]*?rel=\"icon\"[^>]*?href=(['\"])(.*?)\1", self.head, re.S)
        self.assertIsNotNone(match, "head 中缺少 rel=icon 的内联 SVG 图标")
        self.assertIn('type="image/svg+xml"', match.group(0))
        href = html.unescape(match.group(2))
        self.assertTrue(href.startswith("data:image/svg+xml,"), "favicon 必须是内联 SVG data URI")

        payload = unquote(href[len("data:image/svg+xml,"):])
        root = ET.fromstring(payload)
        self.assertEqual(root.tag, "{http://www.w3.org/2000/svg}svg", "必须声明 SVG 命名空间")
        self.assertEqual(root.get("viewBox"), "0 0 64 64")

        nodes = list(root.iter())
        tags = {node.tag.split("}")[-1] for node in nodes}
        self.assertIn("circle", tags, "缺少放大镜镜片")
        self.assertIn("path", tags, "缺少文档/手柄轮廓")
        rects = [node for node in nodes if node.tag.endswith("}rect")]
        self.assertTrue(
            any(rect.get("width") == "64" and rect.get("height") == "64" for rect in rects),
            "需要铺满画布的底色矩形，深浅标签栏都能一眼识别",
        )

        colors = {node.get("fill") for node in nodes} | {node.get("stroke") for node in nodes}
        self.assertIn("#f59e0b", colors, "缺少温暖琥珀金底色")
        self.assertIn("#1c1917", colors, "缺少深墨黑图形")
        self.assertGreaterEqual(contrast_ratio("#f59e0b", "#1c1917"), 4.5, "图标前景与底色对比不足")

    def test_favicon_is_single_and_not_remote(self):
        self.assertEqual(len(re.findall(r"<link\b[^>]*?rel=\"icon\"", self.page)), 1, "只允许一个图标声明")
        self.assertIsNone(re.search(r"<link\b[^>]*?rel=\"icon\"[^>]*?href=\"https?:", self.page))
        self.assertNotIn("favicon.ico", self.head)

    # ---- 零 CDN ----
    def test_zero_cdn_and_no_remote_requests(self):
        for name, text in (("index.html", self.page), ("style.css", self.style), ("app.js", self.script)):
            with self.subTest(file=name):
                self.assertIsNone(re.search(r"https?://", text), f"{name} 出现外部 URL")
        self.assertNotIn("@import", self.style)
        self.assertNotIn("url(", self.style)

        for attribute in re.findall(r'<(?:script|link|img)\b[^>]*?\b(?:src|href)\s*=\s*["\']([^"\']+)', self.page):
            with self.subTest(attribute=attribute):
                self.assertTrue(
                    attribute in ("app.js", "style.css") or attribute.startswith("data:"),
                    f"只允许本地静态资源或内联 data URI，发现 {attribute[:40]}",
                )

        for target in re.findall(r"fetch\(\s*([^,)]+)", self.script):
            with self.subTest(target=target):
                self.assertNotIn("http", target, "前端只允许请求同源相对路径")

        for url in re.findall(r"https?://[^\s\"'`)]+", self.backend):
            with self.subTest(url=url):
                if "{" in url:  # 运行时由 CLI 参数拼装的本机地址
                    self.assertTrue(url.startswith("http://{"), f"模板化地址只允许本机：http://{{...}}，发现 {url}")
                    continue
                self.assertRegex(url, r"^https?://(localhost|127\.0\.0\.1)(:\d+)?(/|$)", "后端只允许访问本机服务")

    # ---- 深色模式 ----
    def test_dark_theme_native_control_contract(self):
        no_comments = re.sub(r"/\*.*?\*/", "", self.style, flags=re.S)
        root = css_block(no_comments, r":root\s*\{")
        light = css_block(no_comments, r'html\[data-theme="light"\]\s*\{')
        self.assertIn("color-scheme: dark", root)
        self.assertIn("color-scheme: light", light)

        required = {
            "占位符": r"::placeholder",
            "下拉框": r"\bselect\b",
            "文本域": r"\btextarea\b",
            "下拉选项": r"\boption\b",
            "禁用态": r":disabled",
            "弹窗遮罩": r"::backdrop",
            "引用高亮": r"\bmark\b",
            "代码块": r"\bpre\b",
            "滚动条": r"scrollbar-color",
            "选区": r"::selection",
        }
        for label, pattern in required.items():
            with self.subTest(label=label):
                self.assertIsNotNone(re.search(pattern, no_comments), f"缺少 {label} 的主题规则")

        root_vars = css_variables(root)
        light_vars = css_variables(light)
        used = set(re.findall(r"var\(\s*(--[\w-]+)", no_comments))
        self.assertTrue(used)
        self.assertEqual(sorted(used - set(root_vars) - set(light_vars)), [], "CSS 使用了未定义的变量")
        self.assertEqual(
            sorted(set(root_vars) - set(light_vars) - {"--radius", "--font", "--mono"}),
            [],
            "深色主题变量未在浅色主题中补齐",
        )

        for name in ("--bg", "--panel-solid", "--dialog-bg", "--code-bg", "--disabled-bg"):
            for label, variables in (("dark", root_vars), ("light", light_vars)):
                with self.subTest(variable=name, theme=label):
                    self.assertIn(name, variables)

        pairs = (
            ("--bg", "--text", 7.0),
            ("--panel-solid", "--text", 7.0),
            ("--dialog-bg", "--text", 7.0),
            ("--code-bg", "--code-text", 7.0),
            ("--disabled-bg", "--disabled-text", 3.0),
        )
        for background, foreground, minimum in pairs:
            for label, variables in (("dark", root_vars), ("light", light_vars)):
                with self.subTest(pair=f"{background}/{foreground}", theme=label):
                    self.assertGreaterEqual(
                        contrast_ratio(variables[background], variables[foreground]),
                        minimum,
                        f"{label} 主题下 {foreground} 在 {background} 上对比不足",
                    )

        for hardcoded in ("background: #fff", "background: white", "color: #000", "color: black"):
            with self.subTest(hardcoded=hardcoded):
                self.assertNotIn(hardcoded, no_comments.lower())

    # ---- 零不安全 innerHTML ----
    def _assert_escaped(self, expression: str, masked: str) -> None:
        expr = expression.strip()
        if re.match(r"^(esc|markTerms)\(", expr):
            return
        if re.match(r"^[A-Za-z_$][\w$]*$", expr):
            guard = re.search(rf"(?:const|let|var)\s+{re.escape(expr)}\s*=", masked)
            self.assertIsNotNone(guard, f"未找到 {expr} 的赋值语句")
            assign = self.script[guard.end():statement_end(masked, guard.end())]
            self.assertTrue(
                "esc(" in assign or "markTerms(" in assign,
                f"{expr} 未经转义就拼接进 HTML",
            )
            return
        call = re.match(r"^([A-Za-z_$][\w$]*)\s*\(", expr)
        if call:
            name = call.group(1)
            definition = re.search(rf"function\s+{re.escape(name)}\s*\(", masked)
            self.assertIsNotNone(definition, f"未找到 HTML 构造函数 {name}")
            body = self.script[definition.start():statement_end(masked, definition.start())]
            self.assertTrue("esc(" in body or "markTerms(" in body, f"{name} 返回的 HTML 未经转义")
            return
        self.fail(f"HTML 模板插值未经转义：{expr}")

    def test_html_templates_escape_every_interpolation(self):
        masked = mask_js(self.script)
        sinks = list(re.finditer(r"\.innerHTML\s*=", masked))
        self.assertGreaterEqual(len(sinks), 8, "innerHTML 汇聚点数量异常")
        tag_like = re.compile(r"<[a-zA-Z/!]")

        # 1) 每个汇聚点都必须有可校验的 HTML 来源：就地模板，或来自含标签模板的函数/变量
        for sink in sinks:
            rhs = self.script[sink.end():statement_end(masked, sink.end())]
            with self.subTest(sink=rhs.strip()[:48]):
                if tag_like.search(rhs):
                    continue
                verified = False
                for name in set(re.findall(r"[A-Za-z_$][\w$]*", rhs)):
                    for pattern in (rf"function\s+{re.escape(name)}\s*\(",
                                    rf"(?:const|let|var)\s+{re.escape(name)}\s*="):
                        found = re.search(pattern, masked)
                        if not found:
                            continue
                        body = self.script[found.start():statement_end(masked, found.start())]
                        if tag_like.search(body):
                            verified = True
                self.assertTrue(verified, "innerHTML 汇聚点没有可校验的 HTML 来源")

        # 2) 全文件：任何含标签的模板字符串（不限于 innerHTML 汇聚点）都必须逐值转义
        checked = 0
        for kind, start, end in scan_js(self.script):
            if kind != "string" or self.script[start] != "`":
                continue
            body = self.script[start + 1:end - 1]
            if not tag_like.search(body):
                continue
            for expression in template_expressions(body):
                with self.subTest(template=body.strip()[:48]):
                    self._assert_escaped(expression, masked)
                checked += 1
        self.assertGreater(checked, 30, "HTML 模板插值检查数量异常")

    # ---- 引用溯源 ----
    def test_citation_trace_contract(self):
        for token in ("cite-jump", "citation-row", "el('sup', 'citation'", "data-src", "data-idx",
                      "traceItem", "showItem", "openDoc", "scrollIntoView", "is-hit", "gotoNextHit"):
            with self.subTest(token=token):
                self.assertIn(token, self.script)
        for element in ('id="doc-trace"', 'id="doc-trace-label"', 'id="btn-next-hit"'):
            with self.subTest(element=element):
                self.assertIn(element, self.page)
        for selector in (".doc-line.hl", ".doc-line.is-hit", "mark.is-current", ".cite-jump", ".doc-trace"):
            with self.subTest(selector=selector):
                self.assertIn(selector, self.style)
        self.assertRegex(self.script, r"openDoc\(item\.doc,\s*item\.start_line,\s*item\.end_line")
        self.assertIn("querySelector('.doc-line.is-hit')", self.script)
        self.assertIn("renderTraceBanner", self.script)

    # ---- 研究笔记导出 ----
    def test_research_note_export_contract(self):
        for token in ("buildSearchNote", "buildAskNote", "citationMarkdown", "exportNote", "copyNote",
                      "writeClipboard", "navigator.clipboard", "text/markdown", "downloadText", "snippetOf"):
            with self.subTest(token=token):
                self.assertIn(token, self.script)
        for token in ("来源文件", "章节标题", "片段摘要", "## 命中片段与来源引用", "## 引用出处"):
            with self.subTest(token=token):
                self.assertIn(token, self.script)
        self.assertIn("link.download = filename", self.script)
        self.assertIn("rag-note-", self.script)
        self.assertIn("-${fileStamp()}.md", self.script)
        for button in ("btn-export-search", "btn-copy-search", "btn-export", "btn-copy-ask"):
            with self.subTest(button=button):
                self.assertIn(f'id="{button}"', self.page)

    # ---- 并排对比 ----
    def test_compare_dialog_contract(self):
        for element in ('<dialog', 'id="compare-dialog"', 'id="compare-columns"',
                        'id="compare-bar"', 'id="compare-status"'):
            with self.subTest(element=element):
                self.assertIn(element, self.page)
        for token in ("MAX_COMPARE = 3", "MIN_COMPARE = 2", "compare-check", "toggleSelection",
                      "renderCompareColumns", "showModal", "closeCompare", "compareTermSets"):
            with self.subTest(token=token):
                self.assertIn(token, self.script)
        for selector in (".compare-dialog", ".compare-dialog::backdrop", ".compare-col",
                         ".compare-text", ".compare-bar", ".compare-pick"):
            with self.subTest(selector=selector):
                self.assertIn(selector, self.style)

        block = re.search(r"function renderCompareColumns\(\) \{.*?\n\}", self.script, re.S)
        self.assertIsNotNone(block, "缺少并排对比渲染函数")
        self.assertNotIn("innerHTML", block.group(0), "对比面板必须走 DOM 文本节点")
        self.assertIn("textContent", block.group(0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
