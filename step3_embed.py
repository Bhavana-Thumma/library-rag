"""
STEP 3 — Generate BGE embeddings for every book and write them
          back to the metadata_embedding and review_embedding columns.

Run:
  pip install psycopg2-binary sentence-transformers torch tqdm python-dotenv
  python step3_embed.py

This script:
  1. Fetches all books that are missing metadata_embedding
  2. Builds the metadata text  (title + authors + genres + synopsis)
  3. Fetches any reviews from the reviews table for review_embedding
  4. Encodes with BAAI/bge-base-en-v1.5
  5. Writes vectors back in batches of 64
"""

import os
import psycopg2
import psycopg2.extras
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.environ["DATABASE_URL"]
EMBED_MODEL  = "BAAI/bge-base-en-v1.5"
BGE_PREFIX   = "Represent this sentence for searching relevant passages: "
BATCH_SIZE   = 64     # encode batch size (fits in 4GB RAM with bge-base)
DB_BATCH     = 200    # rows per DB round-trip


# ── Model ─────────────────────────────────────────────────────────────────────

print(f"Loading model {EMBED_MODEL}  (downloads ~440 MB on first run)...")
model = SentenceTransformer(EMBED_MODEL)
print("Model ready.")


# ── Text builders ─────────────────────────────────────────────────────────────

def build_metadata_text(row: dict) -> str:
    """
    Concatenate the structured fields that describe what a book IS.
    Authors and genres joined as readable strings.
    """
    parts = []
    if row.get("title"):
        parts.append(row["title"])
    if row.get("authors"):
        parts.append("by " + ", ".join(row["authors"]))
    if row.get("genres"):
        parts.append("Genres: " + ", ".join(row["genres"]))
    if row.get("subjects"):
        parts.append("Subjects: " + ", ".join(row["subjects"]))
    if row.get("synopsis"):
        parts.append(row["synopsis"][:800])
    elif row.get("short_description"):
        parts.append(row["short_description"][:400])
    elif row.get("plot_summary"):
        parts.append(row["plot_summary"][:800])
    return " | ".join(parts)


def build_review_text(reviews: list[str]) -> str | None:
    """
    Concatenate up to 10 review snippets (capped at 100 tokens each)
    into a single string for embedding.
    """
    if not reviews:
        return None
    snippets = [r[:500] for r in reviews[:10]]
    return " ||| ".join(snippets)


# ── Encoding ──────────────────────────────────────────────────────────────────

def encode_documents(texts: list[str]) -> np.ndarray:
    """Encode a list of document strings — NO query prefix for documents."""
    return model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
    )


def mean_pool_reviews(review_texts: list[str]) -> np.ndarray:
    """
    Encode each review separately then mean-pool and re-normalise.
    Avoids token truncation from concatenating all reviews at once.
    """
    vecs = model.encode(
        review_texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    pooled = vecs.mean(axis=0)
    norm   = np.linalg.norm(pooled)
    return (pooled / norm) if norm > 0 else pooled


# ── Main embedding pipeline ───────────────────────────────────────────────────

def run():
    conn = psycopg2.connect(DATABASE_URL)
    conn.autocommit = False

    # ── 1. Fetch books missing metadata_embedding ─────────────────────────────
    print("Fetching books without metadata_embedding...")
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("""
            SELECT id, title, authors, genres, subjects,
                   synopsis, short_description, plot_summary
            FROM books
            WHERE metadata_embedding IS NULL
            ORDER BY id
        """)
        books = cur.fetchall()

    print(f"Found {len(books):,} books to embed.")
    if not books:
        print("All books already have metadata_embedding. Nothing to do.")
        conn.close()
        return

    # ── 2. Fetch reviews keyed by isbn13 ─────────────────────────────────────
    print("Fetching reviews...")
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute("""
            SELECT b.id AS book_id, r.review_text
            FROM reviews r
            JOIN books b ON b.isbn13 = r.isbn13
            WHERE r.review_text IS NOT NULL AND r.review_text <> ''
        """)
        review_rows = cur.fetchall()

    reviews_by_id: dict[int, list[str]] = {}
    for row in review_rows:
        reviews_by_id.setdefault(row["book_id"], []).append(row["review_text"])

    print(f"Reviews loaded for {len(reviews_by_id):,} books.")

    # ── 3. Encode + write back in batches ────────────────────────────────────
    update_sql = """
        UPDATE books
        SET metadata_embedding = data.meta_vec::vector,
            review_embedding   = data.rev_vec::vector,
            updated_at         = NOW()
        FROM (VALUES %s) AS data(book_id, meta_vec, rev_vec)
        WHERE books.id = data.book_id::int
    """

    pending    = []
    total_done = 0

    def flush(batch):
        if not batch:
            return
        ids, meta_texts, rev_texts_list = zip(*batch)

        # Encode metadata
        meta_vecs = encode_documents(list(meta_texts))

        # Encode reviews (per-book mean pooling)
        rev_vecs = []
        for rev_list in rev_texts_list:
            if rev_list:
                vec = mean_pool_reviews(rev_list)
            else:
                vec = None
            rev_vecs.append(vec)

        tuples = []
        for book_id, mvec, rvec in zip(ids, meta_vecs, rev_vecs):
            meta_str = "[" + ",".join(f"{x:.8f}" for x in mvec.tolist()) + "]"
            rev_str  = (
                "[" + ",".join(f"{x:.8f}" for x in rvec.tolist()) + "]"
                if rvec is not None else None
            )
            tuples.append((book_id, meta_str, rev_str))

        with conn.cursor() as cur:
            psycopg2.extras.execute_values(
                cur, update_sql, tuples,
                template="(%s, %s, %s)",
                page_size=DB_BATCH
            )
        conn.commit()

    for book in tqdm(books, desc="Embedding books"):
        meta_text = build_metadata_text(dict(book))
        rev_list  = reviews_by_id.get(book["id"], [])

        pending.append((book["id"], meta_text, rev_list))
        total_done += 1

        if len(pending) >= DB_BATCH:
            flush(pending)
            pending = []

    flush(pending)

    # ── 4. Verify ─────────────────────────────────────────────────────────────
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM books WHERE metadata_embedding IS NOT NULL")
        n_meta = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM books WHERE review_embedding IS NOT NULL")
        n_rev  = cur.fetchone()[0]

    conn.close()
    print(f"\nDone. metadata_embedding: {n_meta:,} | review_embedding: {n_rev:,}")


if __name__ == "__main__":
    run()
