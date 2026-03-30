"""
STEP 5 — Three-way hybrid RRF search over the loaded pgvector database.

Run:
  python step5_search.py

Or import hybrid_search() into your own application:
  from step5_search import hybrid_search, hybrid_search_filtered
"""

import os
import psycopg2
import psycopg2.extras
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.environ["DATABASE_URL"]
EMBED_MODEL  = "BAAI/bge-base-en-v1.5"
BGE_PREFIX   = "Represent this sentence for searching relevant passages: "

# RRF weights — must sum to 1.0
W_METADATA = 0.4
W_REVIEWS  = 0.3
W_KEYWORDS = 0.3

RRF_K  = 60    # standard smoothing constant — do not tune without good reason
TOP_K  = 10    # default number of results


# ── Model (loaded once) ───────────────────────────────────────────────────────

print("Loading embedding model...")
model = SentenceTransformer(EMBED_MODEL)
print("Model ready.")


# ── Encoding ──────────────────────────────────────────────────────────────────

def encode_query(text: str) -> list[float]:
    """BGE requires query prefix at query time but NOT at index time."""
    vec = model.encode(BGE_PREFIX + text, normalize_embeddings=True)
    return vec.tolist()


def vector_to_pg(vec: list[float]) -> str:
    """Format a Python list as a pgvector literal string."""
    return "[" + ",".join(f"{v:.8f}" for v in vec) + "]"


# ── Core search ───────────────────────────────────────────────────────────────

SEARCH_SQL = """
WITH

-- ── BM25 keyword leg ─────────────────────────────────────────────────────────
keyword_results AS (
    SELECT
        id,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(
                to_tsvector('english',
                    COALESCE(title, '')        || ' ' ||
                    COALESCE(synopsis, '')     || ' ' ||
                    COALESCE(plot_summary, '')
                ),
                plainto_tsquery('english', %(query)s)
            ) DESC
        ) AS rank
    FROM books
    WHERE
        to_tsvector('english',
            COALESCE(title, '')        || ' ' ||
            COALESCE(synopsis, '')     || ' ' ||
            COALESCE(plot_summary, '')
        ) @@ plainto_tsquery('english', %(query)s)
    LIMIT %(top_k)s
),

-- ── Metadata embedding leg ───────────────────────────────────────────────────
metadata_results AS (
    SELECT
        id,
        ROW_NUMBER() OVER (
            ORDER BY metadata_embedding <=> %(vector)s::vector
        ) AS rank
    FROM books
    WHERE metadata_embedding IS NOT NULL
    LIMIT %(top_k)s
),

-- ── Review embedding leg ─────────────────────────────────────────────────────
review_results AS (
    SELECT
        id,
        ROW_NUMBER() OVER (
            ORDER BY review_embedding <=> %(vector)s::vector
        ) AS rank
    FROM books
    WHERE review_embedding IS NOT NULL
    LIMIT %(top_k)s
),

-- ── Weighted RRF fusion ───────────────────────────────────────────────────────
rrf_scores AS (
    SELECT
        COALESCE(m.id, r.id, k.id) AS id,

        COALESCE(%(w_metadata)s * (1.0 / (%(rrf_k)s + m.rank)), 0) +
        COALESCE(%(w_reviews)s  * (1.0 / (%(rrf_k)s + r.rank)), 0) +
        COALESCE(%(w_keywords)s * (1.0 / (%(rrf_k)s + k.rank)), 0)
            AS rrf_score,

        (m.id IS NOT NULL) AS hit_metadata,
        (r.id IS NOT NULL) AS hit_reviews,
        (k.id IS NOT NULL) AS hit_keywords

    FROM      metadata_results m
    FULL JOIN review_results   r ON r.id = m.id
    FULL JOIN keyword_results  k ON k.id = COALESCE(m.id, r.id)
)

SELECT
    b.id,
    b.isbn13,
    b.title,
    b.authors,
    b.genres,
    b.goodreads_rating,
    b.num_ratings,
    b.short_description,
    b.source,
    s.rrf_score,
    s.hit_metadata,
    s.hit_reviews,
    s.hit_keywords
FROM rrf_scores s
JOIN books b ON b.id = s.id
ORDER BY s.rrf_score DESC
LIMIT %(top_k)s;
"""


def hybrid_search(query: str, top_k: int = TOP_K) -> list[dict]:
    """
    Three-way hybrid search: BM25 + metadata vectors + review vectors.
    Fused with weighted Reciprocal Rank Fusion.

    Args:
        query:  Natural language or keyword query string.
        top_k:  Number of results to return.

    Returns:
        List of book dicts ordered by descending RRF score.
    """
    vec    = encode_query(query)
    params = {
        "query"      : query,
        "vector"     : vector_to_pg(vec),
        "top_k"      : top_k,
        "rrf_k"      : RRF_K,
        "w_metadata" : W_METADATA,
        "w_reviews"  : W_REVIEWS,
        "w_keywords" : W_KEYWORDS,
    }
    with psycopg2.connect(DATABASE_URL) as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(SEARCH_SQL, params)
            return [dict(r) for r in cur.fetchall()]


# ── Filtered search ───────────────────────────────────────────────────────────

def hybrid_search_filtered(
    query:      str,
    genres:     list[str] | None = None,
    language:   str        | None = None,
    min_rating: float      | None = None,
    top_k:      int = TOP_K,
) -> list[dict]:
    """
    Same hybrid search with optional pre-filters applied inside each CTE.
    Filters are plain SQL WHERE clauses — no special vector DB syntax.

    Args:
        query:      Search string.
        genres:     Restrict to books whose genres array overlaps this list.
        language:   Restrict to this language code (e.g. 'en').
        min_rating: Restrict to books with goodreads_rating >= this value.
        top_k:      Number of results to return.
    """
    vec    = encode_query(query)
    params: dict = {
        "query"      : query,
        "vector"     : vector_to_pg(vec),
        "top_k"      : top_k,
        "rrf_k"      : RRF_K,
        "w_metadata" : W_METADATA,
        "w_reviews"  : W_REVIEWS,
        "w_keywords" : W_KEYWORDS,
    }

    filters = []
    if genres:
        filters.append("genres && %(genres)s::text[]")
        params["genres"] = genres
    if language:
        filters.append("language = %(language)s")
        params["language"] = language
    if min_rating is not None:
        filters.append("goodreads_rating >= %(min_rating)s")
        params["min_rating"] = min_rating

    where     = ("WHERE "     + " AND ".join(filters)) if filters else ""
    and_or_wh = ("AND "       + " AND ".join(filters)) if filters else ""
    fts_and   = ("AND "       + " AND ".join(filters)) if filters else ""

    sql = f"""
    WITH
    keyword_results AS (
        SELECT id,
            ROW_NUMBER() OVER (
                ORDER BY ts_rank_cd(
                    to_tsvector('english',
                        COALESCE(title,'') || ' ' ||
                        COALESCE(synopsis,'') || ' ' ||
                        COALESCE(plot_summary,'')
                    ),
                    plainto_tsquery('english', %(query)s)
                ) DESC
            ) AS rank
        FROM books
        {where}
        {'AND' if where else 'WHERE'} to_tsvector('english',
            COALESCE(title,'') || ' ' || COALESCE(synopsis,'') || ' ' || COALESCE(plot_summary,'')
        ) @@ plainto_tsquery('english', %(query)s)
        LIMIT %(top_k)s
    ),
    metadata_results AS (
        SELECT id,
            ROW_NUMBER() OVER (ORDER BY metadata_embedding <=> %(vector)s::vector) AS rank
        FROM books
        {where}
        {'AND' if where else 'WHERE'} metadata_embedding IS NOT NULL
        LIMIT %(top_k)s
    ),
    review_results AS (
        SELECT id,
            ROW_NUMBER() OVER (ORDER BY review_embedding <=> %(vector)s::vector) AS rank
        FROM books
        {where}
        {'AND' if where else 'WHERE'} review_embedding IS NOT NULL
        LIMIT %(top_k)s
    ),
    rrf_scores AS (
        SELECT
            COALESCE(m.id, r.id, k.id) AS id,
            COALESCE(%(w_metadata)s*(1.0/(%(rrf_k)s+m.rank)),0) +
            COALESCE(%(w_reviews)s *(1.0/(%(rrf_k)s+r.rank)),0) +
            COALESCE(%(w_keywords)s*(1.0/(%(rrf_k)s+k.rank)),0) AS rrf_score,
            (m.id IS NOT NULL) AS hit_metadata,
            (r.id IS NOT NULL) AS hit_reviews,
            (k.id IS NOT NULL) AS hit_keywords
        FROM      metadata_results m
        FULL JOIN review_results   r ON r.id = m.id
        FULL JOIN keyword_results  k ON k.id = COALESCE(m.id, r.id)
    )
    SELECT b.id, b.isbn13, b.title, b.authors, b.genres,
           b.goodreads_rating, b.num_ratings, b.short_description, b.source,
           s.rrf_score, s.hit_metadata, s.hit_reviews, s.hit_keywords
    FROM rrf_scores s
    JOIN books b ON b.id = s.id
    ORDER BY s.rrf_score DESC
    LIMIT %(top_k)s;
    """

    with psycopg2.connect(DATABASE_URL) as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, params)
            return [dict(r) for r in cur.fetchall()]


# ── Display helper ────────────────────────────────────────────────────────────

def print_results(results: list[dict], query: str) -> None:
    print(f"\n{'='*65}")
    print(f'Query : "{query}"')
    print(f"{'='*65}")
    if not results:
        print("  No results found.")
        return
    for i, r in enumerate(results, 1):
        authors = ", ".join(r["authors"])    if r["authors"] else "Unknown"
        genres  = ", ".join(r["genres"][:3]) if r["genres"]  else "N/A"
        rating  = f"{r['goodreads_rating']:.1f}" if r["goodreads_rating"] else "N/A"
        legs    = " + ".join(filter(None, [
            "meta"    if r["hit_metadata"] else None,
            "reviews" if r["hit_reviews"]  else None,
            "keyword" if r["hit_keywords"] else None,
        ]))
        print(f"\n {i:>2}. {r['title']}")
        print(f"      Author  : {authors}")
        print(f"      Genres  : {genres}")
        print(f"      Rating  : {rating}   |   RRF: {r['rrf_score']:.6f}   |   Legs: [{legs}]")
        if r["short_description"]:
            print(f"      {r['short_description'][:110].rstrip()}...")


# ── Demo queries ──────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # Semantic query — hits review + metadata vector legs
    print_results(
        hybrid_search("dark atmospheric mystery with unreliable narrator"),
        "dark atmospheric mystery with unreliable narrator"
    )

    # Exact author + title — hits keyword leg strongly
    print_results(
        hybrid_search("Frank Herbert Dune"),
        "Frank Herbert Dune"
    )

    # Mood-based natural language — relies heavily on review vectors
    print_results(
        hybrid_search("books about loneliness and identity"),
        "books about loneliness and identity"
    )

    # Filtered: sci-fi only, rating >= 4.0
    print_results(
        hybrid_search_filtered(
            query      = "space exploration and survival",
            genres     = ["Science Fiction", "Sci-fi", "Science fiction"],
            min_rating = 4.0,
        ),
        "space exploration and survival  [filter: sci-fi, rating>=4.0]"
    )
