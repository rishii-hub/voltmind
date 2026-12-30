#!/usr/bin/env python3
"""Gates 1-2: textbook RAG with verbatim citations, sequential residents.

    uv run --python 3.12 --extra rag python scripts/gate12_rag_check.py [book.pdf] ["question"]

No argument: generates a synthetic 6-page electronics textbook with
known facts and asks about the 555 astable frequency formula (p.4).
Pass: answer confidence Cited, >=1 verified quote, cited page correct
(synthetic mode), embeddings/reranker/LLM never co-resident
(/api/ps empty during CPU stages).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from voltmind.ollama_client import OllamaClient  # noqa: E402
from voltmind.pdf_ingest import ingest_pdf  # noqa: E402
from voltmind.rag import Index, answer, chunk_pages  # noqa: E402
from voltmind.text_models import EmbeddingModel, RerankerModel  # noqa: E402

MODEL = "qwen2.5:3b-instruct-q4_K_M"

PAGES = [
    "Chapter 1: Resistors. Ohm's law states that voltage equals current "
    "multiplied by resistance. Series resistors add directly. Parallel "
    "resistors combine as the reciprocal of the sum of reciprocals.",
    "Chapter 2: Capacitors. A capacitor stores charge Q equals C times V. "
    "The time constant of an RC circuit is tau equals R multiplied by C. "
    "Capacitors block direct current in steady state.",
    "Chapter 3: Diodes. A silicon diode has a forward voltage drop of "
    "approximately 0.7 volts. A zener diode is designed to operate in "
    "reverse breakdown at a specified zener voltage.",
    "Chapter 4: The 555 timer. In astable mode the output frequency is "
    "f equals 1.44 divided by the product of (RA plus twice RB) and C. "
    "The duty cycle is determined by RA and RB. The threshold pin "
    "triggers at two thirds of the supply voltage.",
    "Chapter 5: Op-amps. The ideal op-amp has infinite input impedance "
    "and zero output impedance. Inverting amplifier gain equals negative "
    "Rf divided by Rin. The golden rules assume negative feedback.",
    "Chapter 6: Transistors. The common emitter amplifier voltage gain "
    "is approximately negative Rc divided by re, where re is the "
    "emitter resistance 25 millivolts divided by emitter current.",
]
QUESTION = "What is the frequency formula for a 555 timer in astable mode?"
EXPECTED_PAGE = 4


def make_pdf(path: Path) -> int:
    import pymupdf
    doc = pymupdf.open()
    for text in PAGES:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(60, 60, 540, 760), text,
                            fontsize=12)
    doc.save(path)
    return len(PAGES)


def main() -> int:
    args = sys.argv[1:]
    synthetic = not args
    if synthetic:
        pdf = Path("results/synthetic-textbook.pdf")
        pdf.parent.mkdir(exist_ok=True)
        page_count = make_pdf(pdf)
        question = QUESTION
    else:
        pdf = Path(args[0])
        import pymupdf
        page_count = pymupdf.open(pdf).page_count
        question = args[1] if len(args) > 1 else QUESTION
        if len(args) > 2:  # optional max pages for a first smoke test
            page_count = min(page_count, int(args[2]))
    print(f"ingesting {pdf} ({page_count} pages) out-of-process...")
    batches = ingest_pdf(
        pdf, page_count, batch_size=10, render=False,
        progress=lambda done, total: print(
            f"  ingested {done}/{total} pages", flush=True))
    pages = [(p.page, p.text) for b in batches for p in b.pages]
    chunks = chunk_pages(pdf.name, pages)
    print(f"{len(pages)} pages -> {len(chunks)} chunks")

    client = OllamaClient()
    assert not client.running_models(), "LLM must be evicted during RAG CPU stages"

    embedder = EmbeddingModel()
    vectors = embedder.embed([c.text for c in chunks])
    for chunk, vec in zip(chunks, vectors):
        chunk.embedding = vec
    query_vec = embedder.embed([question])[0]
    embedder.close()
    print(f"embedded {len(chunks)} chunks, embedder evicted")

    index = Index(chunks)
    index.save("data/index.jsonl")
    hits = index.search(question, query_vec, top_k=8)
    print("hybrid hits:", [(h.chunk.page, round(h.score, 3)) for h in hits])

    reranker = RerankerModel()
    scores = reranker.rerank(question, [h.chunk.text for h in hits])
    reranker.close()
    hits = [h for _, h in sorted(zip(scores, hits),
                                 key=lambda t: -t[0])][:4]
    print("reranked pages:", [h.chunk.page for h in hits],
          "reranker evicted")
    assert not client.running_models(), "LLM loaded too early"

    def llm(prompt: str) -> str:
        return client.generate(MODEL, prompt, seed=42, temperature=0.0,
                               num_ctx=4096, num_predict=384
                               ).get("response", "")

    result = answer(question, hits, llm)
    client.evict(MODEL)
    print(f"\nQ: {question}\nA: {result.answer}")
    for cite in result.citations:
        print(f"  [{cite['doc']} p.{cite['page']}] "
              f"verified={cite['verified']} quote={cite['quote'][:120]!r}")
    print(f"confidence: {result.confidence}")

    ok = result.confidence == "Cited"
    if synthetic:
        ok = ok and any(c["page"] == EXPECTED_PAGE and c["verified"]
                        for c in result.citations)
    print(f"GATES 1-2: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
