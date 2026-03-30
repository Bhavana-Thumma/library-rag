"""
STEP 4 — Build HNSW indexes AFTER all embeddings are loaded.

Building indexes after data load is significantly faster than having
indexes in place during bulk inserts — Postgres would otherwise update
the HNSW graph incrementally on every inserted row.

Run:
  python step4_build_indexes.py

This may take a few minutes depending on your Neon tier and row count.
"""

import os
import time
import psycopg2
from dotenv import load_dotenv

load_dotenv()
DATABASE_URL = os.environ["DATABASE_URL"]


INDEXES = [
    {
        "name":    "idx_books_metadata_hnsw",
        "sql":     """
            CREATE INDEX IF NOT EXISTS idx_books_metadata_hnsw
            ON books
            USING hnsw (metadata_embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64)
        """,
        "desc":    "HNSW on metadata_embedding (m=16, ef_construction=64)",
    },
    {
        "name":    "idx_books_review_hnsw",
        "sql":     """
            CREATE INDEX IF NOT EXISTS idx_books_review_hnsw
            ON books
            USING hnsw (review_embedding vector_cosine_ops)
            WITH (m = 16, ef_construction = 64)
        """,
        "desc":    "HNSW on review_embedding (m=16, ef_construction=64)",
    },
    {
        "name":    "idx_books_fts",
        "sql":     """
            CREATE INDEX IF NOT EXISTS idx_books_fts
            ON books
            USING gin (
                to_tsvector('english',
                    COALESCE(title, '')        || ' ' ||
                    COALESCE(synopsis, '')     || ' ' ||
                    COALESCE(plot_summary, '')
                )
            )
        """,
        "desc":    "GIN full-text search index (title + synopsis + plot_summary)",
    },
    {
        "name":    "idx_books_isbn13",
        "sql":     "CREATE INDEX IF NOT EXISTS idx_books_isbn13 ON books (isbn13)",
        "desc":    "B-tree on isbn13 for exact lookups",
    },
]


def build_indexes():
    # Use a long statement timeout — HNSW build on 52k × 768-dim can take
    # several minutes on Neon's free tier.
    conn = psycopg2.connect(DATABASE_URL, options="-c statement_timeout=0")
    conn.autocommit = True
    cur = conn.cursor()

    # Check how many books have embeddings before building
    cur.execute("SELECT COUNT(*) FROM books WHERE metadata_embedding IS NOT NULL")
    n = cur.fetchone()[0]
    print(f"Books with metadata_embedding: {n:,}")
    if n == 0:
        print("No embeddings found. Run step3_embed.py first.")
        cur.close()
        conn.close()
        return

    for idx in INDEXES:
        print(f"\nBuilding: {idx['desc']}...")
        t0 = time.time()
        cur.execute(idx["sql"])
        elapsed = time.time() - t0
        print(f"  Done in {elapsed:.1f}s")

    # Set ef_search for query-time recall (higher = better recall, slower queries)
    # 100 is a good default for tens-of-thousands of books
    print("\nSetting hnsw.ef_search = 100 for query sessions...")
    cur.execute("ALTER DATABASE neondb SET hnsw.ef_search = 100")
    # ^ Change 'neondb' to your actual database name if different

    cur.close()
    conn.close()
    print("\nAll indexes built successfully.")


if __name__ == "__main__":
    build_indexes()
