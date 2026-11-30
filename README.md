# rag-from-scratch

**Ask questions about Turkish tax law and get answers that cite the exact article.**
RAG over the Turkish VAT Law (KDV, No. 3065) and Corporate Tax Law (KVK, No. 5520), built from a handful of
plain functions so every step (chunking, embedding, search, citation, evaluation) is visible and measurable.

> 🇹🇷 Türk vergi mevzuatı (KDV ve Kurumlar Vergisi Kanunu) üzerinde, her cevabı madde ve sayfa numarasıyla veren bir soru-cevap asistanı.

```
$ python -m rag ask "Şirkete ait binek otomobilin alışında ödenen KDV indirilebilir mi?"
Faaliyeti binek otomobil kiralama veya işletme olmayan işletmeler, binek otomobillerinin
alış belgelerinde gösterilen KDV'yi indiremez [1].

Kaynaklar:
  1. KDV md. 30, s. …
```
*(Illustrative shape of the output, not a recorded run.)*

## Architecture

```mermaid
flowchart LR
    A[mevzuat.gov.tr PDFs] --> B[Article-aware chunking<br/>Madde N – … + page metadata]
    B --> C[Embeddings<br/>multilingual-e5-small]
    C --> D[(Vector index<br/>numpy, cosine)]
    B --> E[(BM25 index)]
    Q[Question] --> F{Hybrid search<br/>Reciprocal Rank Fusion}
    D --> F
    E --> F
    F --> G[Claude<br/>answer only from sources,<br/>cite every claim]
    G --> H[Answer + citations<br/>or explicit &quot;I don't know&quot;]
```

| Step | File | What it does |
|---|---|---|
| Load | `rag/loader.py` | Downloads the statutes from mevzuat.gov.tr and keeps `(law, file, page)` for every page |
| Chunk | `rag/chunking.py` | Splits at `Madde N –` / `MADDE 32/A-` / `Geçici Madde`, pulls each article's title line in, windows long articles with overlap. A naive fixed-size chunker is kept as a baseline |
| Embed | `rag/embeddings.py` | `intfloat/multilingual-e5-small` (with the `query:`/`passage:` prefixes E5 needs); a hashing embedder for offline tests |
| Index | `rag/index.py` | Normalised matrix and a dot product, the same thing FAISS `IndexFlatIP` does, with nothing hidden. Supports incremental `add()` |
| Search | `rag/search.py` | Vector, BM25 (Turkish-aware tokenizer: `İ/ı` lower-casing, circumflex folding) and hybrid via RRF |
| Answer | `rag/generate.py` | Numbered sources in the prompt, `[n]` citations mapped back to chunks; out-of-range citations are dropped; refuses when the sources don't answer |
| Measure | `rag/evaluate.py`, `rag/ragas_eval.py` | Test-set sanity check, retrieval grid (no LLM needed), end-to-end answer metrics, Ragas |

## Run

**One command (Docker):**

```bash
cp .env.example .env        # add your ANTHROPIC_API_KEY
docker compose up           # downloads the laws, builds the index, serves http://localhost:8000/docs
```

**Locally:**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
export ANTHROPIC_API_KEY=...

python -m rag download      # KDV + KVK PDFs → data/raw/
python -m rag check         # every expected article/phrase in the test set exists in the text
python -m rag ingest        # chunk → embed → index/
python -m rag ask "Örtülü sermaye ne zaman oluşur?"
python -m rag serve         # FastAPI on :8000
```

If mevzuat.gov.tr blocks the download, save the PDFs by hand from the links in `rag/config.py` into `data/raw/`.
Any other `.pdf`, `.txt` or `.md` you drop there is indexed too.

## Evaluation

The test set (`data/testset.jsonl`) has **50 questions**: 46 answerable from the two laws, each with a reference
answer, the article that answers it and an evidence phrase from that article (all 46 checked against the consolidated
texts on mevzuat.gov.tr on 2026-11-30), plus 4 out-of-scope questions where
the only correct behaviour is to say *"I couldn't find this in the sources."*
`python -m rag check` verifies every expected article exists and contains its evidence phrase before anything is scored.

```bash
make eval-retrieval   # hit@5 and MRR for {article, fixed-1000, fixed-500} × {vector, bm25, hybrid}. No API key needed
make eval-answers     # citation rate, correct-article citation, refusals, tokens, p95 latency (needs API key)
make eval-ragas       # faithfulness, answer relevancy, context precision/recall (pip install -r requirements-eval.txt)
```

Results are written to `results/*.md` and copied below.

### Results

**Retrieval, measured offline** (`results/retrieval_kdv_hashing.md`). Real KDV PDF from mevzuat.gov.tr, 24 KDV questions,
**character n-gram hashing embedder** (lexical, no model download), k=5. A hit means a retrieved chunk is from the
expected article *and* contains the evidence phrase.

| Chunking | Chunks | Search | hit@5 | MRR |
|---|---:|---|---:|---:|
| article-1500/150 | 193 | vector | 0.54 | 0.43 |
| article-1500/150 | 193 | bm25 | 0.75 | 0.57 |
| article-1500/150 | 193 | hybrid | 0.67 | 0.50 |
| article-800/80 | 299 | bm25 | **0.83** | 0.63 |
| article-800/80 | 299 | hybrid | 0.79 | 0.50 |
| fixed-1000/100 | 197 | hybrid | 0.71 | 0.63 |
| fixed-500/50 | 396 | bm25 | **0.83** | 0.62 |
| fixed-500/50 | 396 | hybrid | 0.79 | **0.67** |

What this run says, and what it doesn't:
- With a *lexical* embedder, BM25 is the strongest retriever, and the "vector" side of hybrid adds noise.
  This baseline is what the multilingual-e5 run has to beat.
- Smaller chunks help more than article boundaries do: 1,500-character article windows dilute the evidence. Splitting at
  the article boundary still matters for **citations** (every chunk knows its article), so the next step is article-aware chunks of ~800 characters.
- 24 questions is a small sample; one question is 0.04. Treat differences under ~0.1 as noise.
- The first version of this metric only checked "chunk overlaps the expected article". That flattered fixed windows,
  which often straddle two or three short articles, so the evidence phrase is now required as well.

**Still to run** (needs `ANTHROPIC_API_KEY` and the e5 model): the same grid with `EMBED_BACKEND=st` on both laws,
then `make eval-answers` and `make eval-ragas`:

| Metric | Value |
|---|---:|
| Answers with a citation (in scope) | – |
| Cites the expected article | – |
| Says "I don't know" on out-of-scope questions | – |
| Ragas faithfulness | – |
| Ragas context recall | – |

## Design decisions

- **Chunk at the article boundary.** In a statute the article is the unit of meaning and the unit people cite.
  Fixed-size windows cut articles in half and mix neighbours; the retrieval grid exists to show how much that costs.
- **Hybrid search.** Tax questions mix exact terms ("örtülü sermaye", "md. 30") with paraphrase. BM25 catches the
  first, embeddings the second, and RRF combines them without having to calibrate their scores against each other.
- **Citations are verified, not trusted.** The model cites `[n]`; the code maps each `n` back to a retrieved chunk and drops
  anything that points nowhere.
- **"I don't know" is a feature.** Out-of-scope questions are in the test set on purpose.
- **Retrieval is measured without an LLM**, so every chunking or search change can be re-measured for free.

## What I learned

_To be written after the first full evaluation run: what I tried, what changed the numbers, what didn't work._

## Tests

```bash
pytest          # 26 tests, offline: chunking, search, citations, evaluation, API
```

## License

Code: MIT. The statute texts are official Turkish legislation published on mevzuat.gov.tr; under Article 31 of
Law No. 5846 (FSEK), laws and regulations are not protected by copyright. The test set's reference answers are
summaries for evaluation, not legal advice.
