# rag-document-qa

Ask questions over your own local documents. This is a portfolio sample
project that shows a small retrieval-augmented QA pipeline: chunking, a
term-frequency index, and cosine-similarity ranking. It is not a product
and it has no users, clients, or usage numbers.

Everything runs locally with the Python standard library only. There is no
paid service, no embeddings API, and no network access.

## Install

No dependencies. Python 3.9 or newer is enough:

```bash
python qa.py --help
```

## Run

```bash
# Ask one question
python qa.py --docs docs --query "How do I plan a short video?"

# Show only the best 2 passages
python qa.py --docs docs --query "What is an affiliate link?" --top 2

# Interactive mode
python qa.py --docs docs
```

Add your own `.txt` or `.md` files to a folder and point `--docs` at it.

## Example output

```
$ python qa.py --docs docs --query "How do I plan a short video?"

Question: How do I plan a short video?

--- Passage 1 (score 0.42, from short-video-planning.md) ---
Start from one clear message. A short video works when the viewer can
repeat the point back in one sentence. ...
```

## How it works

1. **Load**: every `.txt` and `.md` file in the folder is read.
2. **Chunk**: text is split into passages of roughly 800 characters on
   paragraph boundaries.
3. **Rank**: the question and each passage become term-frequency vectors
   (stopwords removed). Passages are ranked by cosine similarity.
4. **Answer**: the top passages are printed with their score and source
   file, so the answer is always traceable to a document.

## Project layout

- `qa.py` — the whole pipeline (loading, chunking, ranking, CLI)
- `docs/` — two short sample documents used by the examples
- `requirements.txt` — intentionally empty, standard library only

## Limitations

This is a keyword-similarity sample, not a semantic search engine. It
matches words, not meaning, so a question phrased with different words
than the document may score low.
