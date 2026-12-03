#!/usr/bin/env python3
"""rag-document-qa: ask questions over your own local documents.

A small retrieval-augmented QA sample. It reads plain text and Markdown
files from a folder, splits them into chunks, ranks the chunks by TF cosine
similarity against the question, and prints the most relevant passages as
the answer. Everything runs locally with the standard library only: no
paid service, no embeddings API, no network.

Usage:
    python qa.py --docs docs --query "How do I plan a short video?"
    python qa.py --docs docs --query "What is an affiliate link?" --top 2
    python qa.py --docs docs            # interactive mode
"""

import argparse
import math
import os
import re
import sys
from collections import Counter

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "for",
    "with", "is", "are", "was", "were", "be", "been", "it", "its", "this",
    "that", "these", "those", "i", "you", "he", "she", "we", "they", "as",
    "at", "by", "from", "how", "what", "when", "where", "why", "which",
    "can", "could", "should", "would", "do", "does", "did", "have", "has",
    "had", "not", "no", "so", "if", "then", "than", "too", "very",
}


def tokenize(text: str) -> list:
    """Lowercase words, dropping stopwords and very short tokens."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


def chunk_text(text: str, chunk_size: int = 800) -> list:
    """Split text into chunks on paragraph boundaries."""
    chunks = []
    current = ""
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(current) + len(paragraph) > chunk_size and current:
            chunks.append(current.strip())
            current = paragraph
        else:
            current = f"{current}\n\n{paragraph}".strip() if current else paragraph
    if current:
        chunks.append(current.strip())
    return chunks


def load_documents(folder: str) -> list:
    """Load .txt and .md files from a folder into (source, chunk) pairs."""
    if not os.path.isdir(folder):
        print(f"Folder not found: {folder}", file=sys.stderr)
        sys.exit(1)
    documents = []
    for name in sorted(os.listdir(folder)):
        if not name.endswith((".txt", ".md")):
            continue
        path = os.path.join(folder, name)
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        for chunk in chunk_text(text):
            documents.append((name, chunk))
    if not documents:
        print(f"No .txt or .md files found in {folder}", file=sys.stderr)
        sys.exit(1)
    return documents


def cosine_similarity(counter_a: Counter, counter_b: Counter) -> float:
    """Cosine similarity between two term-frequency counters."""
    shared = set(counter_a) & set(counter_b)
    dot = sum(counter_a[w] * counter_b[w] for w in shared)
    norm_a = math.sqrt(sum(v * v for v in counter_a.values()))
    norm_b = math.sqrt(sum(v * v for v in counter_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def answer(documents: list, query: str, top: int) -> list:
    """Rank chunks by similarity to the query. Returns (score, source, chunk)."""
    query_terms = Counter(tokenize(query))
    scored = []
    for source, chunk in documents:
        score = cosine_similarity(query_terms, Counter(tokenize(chunk)))
        scored.append((score, source, chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:top]


def print_answer(query: str, results: list) -> None:
    print(f"\nQuestion: {query}\n")
    if not results or results[0][0] == 0:
        print("No relevant passage found in the documents.")
        return
    for rank, (score, source, chunk) in enumerate(results, start=1):
        print(f"--- Passage {rank} (score {score:.2f}, from {source}) ---")
        print(chunk)
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask questions over local documents.")
    parser.add_argument("--docs", default="docs", help="Folder with .txt/.md files.")
    parser.add_argument("--query", help="Question to ask. Without it, starts interactive mode.")
    parser.add_argument("--top", type=int, default=3, help="Passages to show (default: 3).")
    args = parser.parse_args()

    documents = load_documents(args.docs)
    print(f"Loaded {len(documents)} chunks from {args.docs}/")

    if args.query:
        print_answer(args.query, answer(documents, args.query, args.top))
        return

    print("Interactive mode. Type 'quit' to exit.")
    while True:
        try:
            query = input("question: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return
        if query.lower() in ("quit", "exit"):
            print("Goodbye!")
            return
        if not query:
            continue
        print_answer(query, answer(documents, query, args.top))


if __name__ == "__main__":
    main()
