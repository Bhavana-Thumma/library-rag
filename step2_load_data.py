"""
STEP 2 — Download GoodReads Best Books Ever + CMU Book Summaries,
          merge them, and load into the books table.

Datasets:
  GoodReads Best Books Ever (52,478 records)
    → https://zenodo.org/records/4265096
    → Download: best_books_ever.csv

  CMU Book Summary Dataset (16,559 records)
    → https://www.cs.cmu.edu/~dbamman/booksummaries.html
    → Download: booksummaries.tar.gz  (contains booksummaries.txt, TSV format)

Place both files in the same folder as this script, then run:
  pip install psycopg2-binary pandas python-dotenv tqdm
  python step2_load_data.py

The script:
  1. Parses both datasets
  2. Merges on ISBN then title+author fuzzy match
  3. Bulk inserts in batches of 200 using execute_values
"""

import os
import re
import ast
import csv
import psycopg2
import psycopg2.extras
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()
DATABASE_URL = os.environ["DATABASE_URL"]

GOODREADS_FILE = "books_1.Best_Books_Ever.csv"
CMU_FILE       = "booksummaries.txt"
BATCH_SIZE     = 200


# ── Parsers ───────────────────────────────────────────────────────────────────

def parse_goodreads(filepath: str) -> pd.DataFrame:
    """Parse the GoodReads Best Books Ever CSV from Zenodo."""
    print(f"Reading GoodReads dataset from {filepath}...")
    df = pd.read_csv(filepath, low_memory=False)

    # Normalise column names to lowercase with underscores
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Extract the columns we care about — column names vary slightly by export
    col_map = {
        "title":          ["title"],
        "authors":        ["author", "authors"],
        "isbn13":         ["isbn13", "isbn"],
        "genres":         ["genres", "genre"],
        "rating":         ["rating", "avg_rating", "averagerating"],
        "num_ratings":    ["numratings", "num_ratings", "ratingscount"],
        "description":    ["description", "synopsis", "short_description"],
        "cover_url":      ["coverimg", "cover_image_url", "imageurl"],
        "publish_date":   ["publishdate", "publish_date", "firstpublishdate"],
        "pages":          ["pages", "numpages"],
        "publisher":      ["publisher"],
        "series":         ["series"],
        "awards":         ["awards"],
    }

    out = {}
    for target, candidates in col_map.items():
        for c in candidates:
            if c in df.columns:
                out[target] = df[c]
                break
        else:
            out[target] = None

    result = pd.DataFrame(out)

    # Clean ISBN — keep only 13-digit strings
    if result["isbn13"] is not None:
        result["isbn13"] = (
            result["isbn13"]
            .astype(str)
            .str.replace(r"\D", "", regex=True)
            .where(lambda s: s.str.len() == 13, other=None)
        )

    # Authors: turn "Author Name" string into a list
    def parse_authors(val):
        if pd.isna(val):
            return []
        val = str(val)
        # Already a Python list string?
        if val.startswith("["):
            try:
                return ast.literal_eval(val)
            except Exception:
                pass
        return [a.strip() for a in val.split(",") if a.strip()]

    result["authors"] = result["authors"].apply(parse_authors)

    # Genres: same treatment
    def parse_list_field(val):
        if pd.isna(val):
            return []
        val = str(val)
        if val.startswith("["):
            try:
                return ast.literal_eval(val)
            except Exception:
                pass
        return [v.strip() for v in val.split(",") if v.strip()]

    result["genres"] = result["genres"].apply(parse_list_field)
    result["awards"] = result["awards"].apply(parse_list_field)

    result["source"] = "goodreads_bbe"
    print(f"  Parsed {len(result):,} GoodReads records.")
    return result


def parse_cmu(filepath: str) -> pd.DataFrame:
    """
    Parse the CMU Book Summary Dataset.
    Tab-separated: Wikipedia_ID, Freebase_ID, Title, Author, Pub_Date, Genres, Summary
    """
    print(f"Reading CMU dataset from {filepath}...")
    rows = []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                continue
            _, _, title, author, pub_date, genres_raw, summary = parts[:7]

            # Genres stored as Freebase JSON dict — extract values
            genres = []
            try:
                gdict = ast.literal_eval(genres_raw)
                genres = list(gdict.values()) if isinstance(gdict, dict) else []
            except Exception:
                pass

            rows.append({
                "title":        title.strip(),
                "authors":      [author.strip()] if author.strip() else [],
                "publish_date": pub_date.strip() or None,
                "genres":       genres,
                "plot_summary": summary.strip(),
                "source":       "cmu",
            })

    df = pd.DataFrame(rows)
    print(f"  Parsed {len(df):,} CMU records.")
    return df


# ── Merge ─────────────────────────────────────────────────────────────────────

def merge_datasets(gr: pd.DataFrame, cmu: pd.DataFrame) -> pd.DataFrame:
    """
    Merge GoodReads and CMU on normalised title+first_author.
    CMU contributes plot_summary; GoodReads contributes everything else.
    Records present in only one dataset are kept as-is.
    """
    print("Merging datasets...")

    def normalise(s):
        if not s:
            return ""
        return re.sub(r"[^a-z0-9]", "", str(s).lower())

    gr["_key"] = gr.apply(
        lambda r: normalise(r["title"]) + "_" + normalise(
            r["authors"][0] if r["authors"] else ""
        ), axis=1
    )
    cmu["_key"] = cmu.apply(
        lambda r: normalise(r["title"]) + "_" + normalise(
            r["authors"][0] if r["authors"] else ""
        ), axis=1
    )

    cmu_summaries = cmu[["_key", "plot_summary"]].drop_duplicates("_key")
    merged = gr.merge(cmu_summaries, on="_key", how="left")

    # Append CMU-only records (not in GoodReads)
    gr_keys = set(gr["_key"])
    cmu_only = cmu[~cmu["_key"].isin(gr_keys)].copy()
    merged = pd.concat([merged, cmu_only], ignore_index=True)

    merged.drop(columns=["_key"], inplace=True)

    print(f"  Merged dataset: {len(merged):,} total records.")
    return merged


# ── Load ──────────────────────────────────────────────────────────────────────

def safe_date(val):
    """Convert various date strings to YYYY-MM-DD or None."""
    if pd.isna(val) or not str(val).strip():
        return None
    val = str(val).strip()
    for fmt in ("%Y-%m-%d", "%Y", "%B %Y", "%b %Y", "%B %d, %Y"):
        try:
            return pd.to_datetime(val, format=fmt).strftime("%Y-%m-%d")
        except Exception:
            pass
    try:
        return pd.to_datetime(val, infer_datetime_format=True).strftime("%Y-%m-%d")
    except Exception:
        return None


def safe_int(val):
    try:
        return int(float(val))
    except Exception:
        return None


def safe_float(val):
    try:
        return float(val)
    except Exception:
        return None


def load_to_db(df: pd.DataFrame):
    # Deduplicate before insert — ON CONFLICT cannot update same row twice
    before = len(df)
    df = df.copy()
    has_isbn = df["isbn13"].notna() & (df["isbn13"].astype(str).str.len() == 13)
    df_with    = df[has_isbn].drop_duplicates(subset=["isbn13"], keep="first")
    df_without = df[~has_isbn].copy()
    df_without["_title_lower"] = df_without["title"].str.lower().str.strip()
    df_without = df_without.drop_duplicates(subset=["_title_lower"], keep="first")
    df_without = df_without.drop(columns=["_title_lower"])
    df = pd.concat([df_with, df_without], ignore_index=True)
    print(f"Loading {len(df):,} records into Neon (dropped {before - len(df):,} duplicates)...")
    conn = psycopg2.connect(DATABASE_URL)
    cur  = conn.cursor()

    insert_sql = """
    INSERT INTO books (
        isbn13, title, authors, genres, publish_date,
        short_description, synopsis, plot_summary,
        cover_image_url, goodreads_rating, num_ratings,
        pages, publisher, series, awards, source
    )
    VALUES %s
    ON CONFLICT (isbn13) DO UPDATE SET
        plot_summary   = EXCLUDED.plot_summary,
        genres         = EXCLUDED.genres,
        updated_at     = NOW()
    """

    def row_tuple(r):
        isbn = r.get("isbn13")
        isbn = isbn if isinstance(isbn, str) and len(isbn) == 13 else None
        return (
            isbn,
            str(r.get("title", ""))[:500] or "Untitled",
            r.get("authors") or [],
            r.get("genres")  or [],
            safe_date(r.get("publish_date")),
            str(r.get("description", "") or "")[:1000] or None,
            str(r.get("synopsis",     "") or "")[:5000] or None,
            str(r.get("plot_summary", "") or "")[:10000] or None,
            str(r.get("cover_url",    "") or "") or None,
            safe_float(r.get("rating")),
            safe_int(r.get("num_ratings")),
            safe_int(r.get("pages")),
            str(r.get("publisher", "") or "") or None,
            str(r.get("series",    "") or "") or None,
            r.get("awards") or [],
            str(r.get("source", "unknown")),
        )

    records = df.to_dict(orient="records")
    batches  = [records[i:i+BATCH_SIZE] for i in range(0, len(records), BATCH_SIZE)]
    inserted = 0

    for batch in tqdm(batches, desc="Inserting batches"):
        tuples = [row_tuple(r) for r in batch]
        psycopg2.extras.execute_values(
            cur, insert_sql, tuples,
            template="""(
                %s, %s, %s::text[], %s::text[], %s,
                %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::text[], %s
            )""",
            page_size=BATCH_SIZE
        )
        inserted += len(tuples)

    conn.commit()
    cur.close()
    conn.close()
    print(f"Inserted/updated {inserted:,} records.")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    goodreads_df = parse_goodreads(GOODREADS_FILE)
    cmu_df       = parse_cmu(CMU_FILE)
    merged_df    = merge_datasets(goodreads_df, cmu_df)
    load_to_db(merged_df)
    print("Step 2 complete. Books loaded into Neon.")
