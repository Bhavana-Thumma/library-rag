# Library RAG — Full Pipeline Prototype

Three-way hybrid search (BM25 + metadata vectors + review vectors)
over GoodReads + CMU book data, stored in Neon (hosted Postgres + pgvector).

---

## Prerequisites

- Python 3.10+
- A free Neon account → https://neon.tech
- ~4 GB RAM (for BGE-base embedding model)

---

## Setup

### 1. Install dependencies
```
pip install -r requirements.txt
```

### 2. Create a .env file
```
DATABASE_URL=postgresql://user:password@ep-xxx.us-east-2.aws.neon.tech/neondb
```
Get this connection string from your Neon project dashboard → Connection Details.

### 3. Download the datasets

**GoodReads Best Books Ever (52,478 records)**
- Go to: https://zenodo.org/records/4265096
- Download: best_books_ever.csv
- Place in this folder

**CMU Book Summary Dataset (16,559 records)**
- Go to: https://www.cs.cmu.edu/~dbamman/booksummaries.html
- Download: booksummaries.tar.gz
- Extract — you want the file: booksummaries.txt
- Place in this folder

---

## Run the pipeline

Run each step in order:

```bash
# Step 1 — Connect to Neon and create all tables + extensions
python step1_setup_db.py

# Step 2 — Load GoodReads + CMU data into the books table
python step2_load_data.py

# Step 3 — Generate BGE embeddings and write to metadata_embedding + review_embedding
#           Downloads BAAI/bge-base-en-v1.5 (~440 MB) on first run
#           Takes ~20-40 min on CPU, ~5 min on GPU
python step3_embed.py

# Step 4 — Build HNSW indexes (run AFTER embeddings are loaded, not before)
python step4_build_indexes.py

# Step 5 — Run hybrid search queries
python step5_search.py
```

---

## How the search works

Each query runs three retrieval legs in parallel inside a single SQL query:

| Leg | Method | Best for |
|-----|--------|----------|
| Metadata | BGE-base cosine similarity on title+authors+genres+synopsis | Semantic / mood / theme queries |
| Reviews | BGE-base cosine similarity on mean-pooled reader reviews | Tone / atmosphere / feeling queries |
| Keywords | BM25 (tsvector + ts_rank_cd) | Exact author names, titles, ISBNs |

The three ranked lists are fused with **Reciprocal Rank Fusion (k=60)**,
weighted at 0.4 metadata / 0.3 reviews / 0.3 keywords.

---

## Weights and tuning

Edit these constants at the top of step5_search.py:

```python
W_METADATA = 0.4   # increase if exact catalogue queries dominate
W_REVIEWS  = 0.3   # increase if mood/tone queries dominate
W_KEYWORDS = 0.3   # increase if title/author lookups dominate
RRF_K      = 60    # leave at 60 unless you have evaluation data
TOP_K      = 10    # results per query
```
