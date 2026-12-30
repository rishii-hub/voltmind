"""Gate 1-2: textbook RAG with verbatim citations.

Pipeline (sequential residents, per Gate 0):
  ingest PDF out-of-process -> chunk -> embed (CPU ONNX) -> evict ->
  hybrid BM25+dense retrieval -> rerank (CPU ONNX) -> evict ->
  LLM answers from retrieved chunks only, citing [doc p.N] ->
  citation check: quoted text must fuzzy-match the cited chunk.

The LLM never answers from memory: if retrieval finds nothing above
threshold, the answer is an honest "not in the indexed text".
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence


@dataclass
class Chunk:
    doc: str
    page: int  # 1-based
    text: str
    embedding: list[float] = field(default_factory=list)


@dataclass
class Hit:
    chunk: Chunk
    score: float


def chunk_pages(doc: str, pages: Sequence[tuple[int, str]],
                max_chars: int = 900, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page_no, text in pages:
        text = re.sub(r"\s+", " ", text).strip()
        # de-hyphenate line-break splits: "cur- rent" -> "current"
        text = re.sub(r"(\w)- (\w)", r"\1\2", text)
        if not text:
            continue
        start = 0
        while start < len(text):
            end = min(start + max_chars, len(text))
            if end < len(text):  # prefer sentence boundary
                cut = text.rfind(". ", start + max_chars // 2, end)
                if cut > start:
                    end = cut + 1
            piece = text[start:end].strip()
            if piece:
                chunks.append(Chunk(doc, page_no, piece))
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class Index:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self._df: Counter = Counter()
        self._tf: list[Counter] = []
        for chunk in chunks:
            tf = Counter(_tokens(chunk.text))
            self._tf.append(tf)
            self._df.update(tf.keys())
        self._avg_len = (sum(sum(tf.values()) for tf in self._tf)
                         / max(len(chunks), 1))

    def bm25(self, query: str) -> list[float]:
        n = len(self.chunks)
        scores = [0.0] * n
        for term in _tokens(query):
            df = self._df.get(term, 0)
            if not df:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for i, tf in enumerate(self._tf):
                f = tf.get(term, 0)
                if f:
                    dl = sum(tf.values())
                    scores[i] += idf * f * 2.2 / (
                        f + 1.2 * (0.25 + 0.75 * dl / self._avg_len))
        return scores

    def dense(self, query_vec: Sequence[float]) -> list[float]:
        def cos(a, b):
            dot = sum(x * y for x, y in zip(a, b))
            na = math.sqrt(sum(x * x for x in a))
            nb = math.sqrt(sum(y * y for y in b))
            return dot / (na * nb) if na and nb else 0.0
        return [cos(query_vec, c.embedding) if c.embedding else 0.0
                for c in self.chunks]

    def search(self, query: str, query_vec: Sequence[float] | None = None,
               top_k: int = 8) -> list[Hit]:
        bm = self.bm25(query)
        dn = self.dense(query_vec) if query_vec is not None else [0.0] * len(bm)
        bm_max = max(bm) if bm and max(bm) > 0 else 1.0
        fused = [0.5 * (b / bm_max) + 0.5 * max(d, 0.0)
                 for b, d in zip(bm, dn)]
        order = sorted(range(len(fused)), key=lambda i: -fused[i])
        return [Hit(self.chunks[i], fused[i]) for i in order[:top_k]
                if fused[i] > 0]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with Path(path).open("w") as fh:
            for c in self.chunks:
                fh.write(json.dumps({"doc": c.doc, "page": c.page,
                                     "text": c.text,
                                     "embedding": c.embedding}) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "Index":
        chunks = []
        for line in Path(path).read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                chunks.append(Chunk(d["doc"], d["page"], d["text"],
                                    d.get("embedding", [])))
        return cls(chunks)


def normalize(text: str) -> str:
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text.lower())
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


def verify_quote(quote: str, chunk_text: str) -> bool:
    """Normalized fuzzy substring: >=80% of quote words appear in order
    as a contiguous-ish span of the chunk (tolerates OCR/PDF noise)."""
    q, c = normalize(quote), normalize(chunk_text)
    if not q:
        return False
    if q in c:
        return True
    q_words, c_words = q.split(), c.split()
    if len(q_words) < 4:
        return q in c
    # longest prefix of the quote that appears verbatim
    for take in range(len(q_words), 3, -1):
        if " ".join(q_words[:take]) in c:
            return take / len(q_words) >= 0.8
    return False


@dataclass
class RagAnswer:
    answer: str
    citations: list[dict]  # {doc, page, quote, verified}
    confidence: str  # Cited | Unverified
    hits: list[Hit]


def answer_prompt(question: str, hits: list[Hit],
                  style: str = "steps") -> str:
    sources = "\n\n".join(
        f"[{i + 1}] ({h.chunk.doc} p.{h.chunk.page}) {h.chunk.text}"
        for i, h in enumerate(hits))
    style_line = (
        "Write the answer as numbered steps (1. 2. 3.), one idea per "
        "step, showing the reasoning in order."
        if style == "steps" else
        "Give only the final answer in one or two sentences. "
        "No working, no steps.")
    return f"""Answer the question using ONLY the sources below.
{style_line}
Reply with ONLY a JSON object:
{{"answer": "<answer>", "citations": [{{"source": <number>,
"quote": "<short verbatim quote, max 25 words, copied exactly from that source>"}}]}}
If the sources do not contain the answer, set answer to
"Not in the indexed text." and citations to [].

Sources:
{sources}

Question: {question}
JSON:"""


def answer(question: str, hits: list[Hit],
           llm: Callable[[str], str], style: str = "steps") -> RagAnswer:
    from .pipeline import parse_json_reply

    if not hits:
        return RagAnswer("Not in the indexed text.", [], "Unverified", [])
    try:
        reply = parse_json_reply(llm(answer_prompt(question, hits, style)))
        text = str(reply.get("answer", "")).strip()
        raw_cites = reply.get("citations") or []
    except Exception:  # noqa: BLE001
        return RagAnswer("Not in the indexed text.", [], "Unverified", hits)
    citations = []
    for cite in raw_cites:
        try:
            hit = hits[int(cite["source"]) - 1]
        except (KeyError, ValueError, IndexError, TypeError):
            continue
        quote = str(cite.get("quote", ""))
        verified = verify_quote(quote, hit.chunk.text)
        if not verified:
            # Model often quotes a real passage but attributes it to
            # the wrong source number; reassign if it verifies elsewhere.
            for other in hits:
                if verify_quote(quote, other.chunk.text):
                    hit, verified = other, True
                    break
        citations.append({
            "doc": hit.chunk.doc, "page": hit.chunk.page, "quote": quote,
            "verified": verified})
    verified = [c for c in citations if c["verified"]]
    confidence = "Cited" if verified and text else "Unverified"
    if not verified:
        text = text or "Not in the indexed text."
    return RagAnswer(text, citations, confidence, hits)
