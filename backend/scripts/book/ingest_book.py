"""Ingest the Chesterton book into its OWN Pinecone namespace (never the Nova one).

Usage:
    python scripts/book/ingest_book.py --preview                 # clean only, no network
    python scripts/book/ingest_book.py --chunker recursive       # chunk + embed + index
    python scripts/book/ingest_book.py --chunker semantic        # project SemanticChunker
"""
import argparse
import bisect
import os
import re
import sys
from collections import Counter
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--preview", action="store_true")
ap.add_argument("--dump", help="write the cleaned text (with page markers) to this path")
ap.add_argument("--chunker", choices=["recursive", "semantic"], default="recursive")
args = ap.parse_args()

# Must be set before support_agent.config is imported.
COLLECTION = f"history_book_chesterton_{args.chunker}"
os.environ["PINECONE_NAMESPACE"] = COLLECTION

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from support_agent.parsers import parse_pdf  # noqa: E402

BOOK = ROOT / "data_book" / "chesterton_short_history_of_england.pdf"
FIRST_PAGE, LAST_PAGE = 13, 253  # Introduction .. Conclusion; the rest is imprint + adverts
RUNNING_HEADER = "A SHORT HISTORY OF ENGLAND"


def clean_pages(text: str) -> list[tuple[int, str]]:
    raw = re.split(r"\n\n(?=\[Page \d+\]\n)", text)

    # all-caps first lines that repeat across pages are running chapter headers
    first_lines = Counter()
    for p in raw:
        body = p.split("\n")[1:]
        if body and body[0].strip():
            first_lines[body[0].strip()] += 1
    headers = {l for l, n in first_lines.items() if l.isupper() and n >= 3}
    headers.add(RUNNING_HEADER)

    pages = []
    for p in raw:
        marker, *body = p.split("\n")
        number = int(re.search(r"\d+", marker).group())
        if not FIRST_PAGE <= number <= LAST_PAGE:
            continue
        if body and body[0].strip() in headers:
            body = body[1:]
        body_text = "\n".join(body)
        body_text = re.sub(r"([a-z])-\n([a-z])", r"\1\2", body_text)  # de-hyphenate
        body_text = body_text.replace("�", "")
        if len(body_text.strip()) < 100:
            continue
        pages.append((number, body_text.strip()))
    return pages


def recursive_chunks(pages: list[tuple[int, str]], source: str) -> list[dict]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    full, starts, numbers = "", [], []
    for number, body in pages:
        starts.append(len(full))
        numbers.append(number)
        full += body + "\n\n"

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200, chunk_overlap=200, add_start_index=True)
    out = []
    for i, d in enumerate(splitter.create_documents([full])):
        s = d.metadata["start_index"]
        first = numbers[bisect.bisect_right(starts, s) - 1]
        last = numbers[bisect.bisect_right(starts, s + len(d.page_content) - 1) - 1]
        out.append({
            "source": source, "source_type": "pdf", "chunk_id": i + 1,
            "text": d.page_content,
            "metadata": {"pages": f"{first}-{last}", "first_page": str(first)},
        })
    return out


def main() -> None:
    doc = parse_pdf(BOOK)
    pages = clean_pages(doc.text)
    total = sum(len(b) for _, b in pages)
    print(f"raw chars: {len(doc.text)} -> cleaned: {total} | pages kept: {len(pages)} "
          f"({pages[0][0]}..{pages[-1][0]})")
    if args.dump:
        Path(args.dump).write_text(
            "\n\n".join(f"[Page {n}]\n{b}" for n, b in pages), encoding="utf-8")
        print("dumped cleaned text to", args.dump)
    if args.preview:
        return

    from support_agent.config import get_settings
    from support_agent.pinecone_store import count, ensure_indexes, index_chunks

    name = get_settings().pinecone_namespace
    assert name == COLLECTION, name
    if args.chunker == "recursive":
        chunks = recursive_chunks(pages, str(BOOK.resolve()))
    else:
        from support_agent.chunking import chunk_documents
        text = "\n\n".join(f"[Page {n}]\n{b}" for n, b in pages)
        chunks = chunk_documents([doc.model_copy(update={"text": text})])

    sizes = sorted(len(c["text"]) for c in chunks)
    print(f"chunks: {len(chunks)} | chars min/median/p90/max: "
          f"{sizes[0]}/{sizes[len(sizes) // 2]}/{sizes[int(len(sizes) * .9)]}/{sizes[-1]}")
    ensure_indexes()
    index_chunks(chunks)  # ids are deterministic, so re-runs are idempotent
    print("indexed into namespace", name, "| chunks:", count(name), "(count can lag a few seconds)")


if __name__ == "__main__":
    main()
