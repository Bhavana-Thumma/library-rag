"""
STEP 1 — Connect to Neon and create the full schema.

Before running:
  1. Create a free Neon account at https://neon.tech
  2. Create a new project — Neon gives you a connection string like:
       postgresql://user:password@ep-xxx.us-east-2.aws.neon.tech/neondb
  3. Paste that string into your .env file as DATABASE_URL=...

Run:
  pip install psycopg2-binary python-dotenv
  python step1_setup_db.py
"""

import os
import psycopg2
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.environ["DATABASE_URL"]

SCHEMA_SQL = """
-- ── Extensions ────────────────────────────────────────────────────────────────
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- ── Core book catalogue ───────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS books (
    id                  SERIAL PRIMARY KEY,
    isbn13              VARCHAR(13) UNIQUE,
    isbn10              VARCHAR(10),
    title               TEXT NOT NULL,
    authors             TEXT[],
    publisher           TEXT,
    publish_date        DATE,
    first_publish_date  DATE,
    genres              TEXT[],
    subjects            TEXT[],
    language            VARCHAR(10) DEFAULT 'en',
    pages               INTEGER,
    edition             TEXT,
    series              TEXT,
    short_description   TEXT,
    synopsis            TEXT,
    plot_summary        TEXT,
    cover_image_url     TEXT,
    goodreads_rating    FLOAT,
    num_ratings         INTEGER,
    awards              TEXT[],
    source              TEXT,
    metadata_embedding  vector(768),
    review_embedding    vector(768),
    created_at          TIMESTAMP DEFAULT NOW(),
    updated_at          TIMESTAMP DEFAULT NOW()
);

-- ── Inventory ─────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS inventory (
    id              SERIAL PRIMARY KEY,
    isbn13          VARCHAR(13) REFERENCES books(isbn13),
    copy_number     INTEGER NOT NULL,
    barcode         VARCHAR(50) UNIQUE,
    condition       VARCHAR(20) DEFAULT 'good',
    location        TEXT,
    date_acquired   DATE,
    is_active       BOOLEAN DEFAULT TRUE,
    UNIQUE(isbn13, copy_number)
);

-- ── Users ─────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS users (
    id              SERIAL PRIMARY KEY,
    user_id         VARCHAR(50) UNIQUE NOT NULL,
    name            TEXT NOT NULL,
    email           TEXT UNIQUE NOT NULL,
    join_date       DATE DEFAULT CURRENT_DATE,
    favorite_genres TEXT[],
    is_active       BOOLEAN DEFAULT TRUE
);

-- ── Borrows ───────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS borrows (
    id              SERIAL PRIMARY KEY,
    inventory_id    INTEGER REFERENCES inventory(id),
    user_id         VARCHAR(50) REFERENCES users(user_id),
    borrow_date     DATE DEFAULT CURRENT_DATE,
    due_date        DATE NOT NULL,
    return_date     DATE,
    status          VARCHAR(20) DEFAULT 'active',
    renewed_count   INTEGER DEFAULT 0
);

-- ── Reviews ───────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS reviews (
    id              SERIAL PRIMARY KEY,
    isbn13          VARCHAR(13) REFERENCES books(isbn13),
    user_id         VARCHAR(50),
    rating          INTEGER CHECK (rating BETWEEN 1 AND 5),
    review_text     TEXT,
    date_posted     DATE,
    spoiler_flag    BOOLEAN DEFAULT FALSE,
    source          VARCHAR(20)
);

-- ── Search logs ───────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS search_logs (
    id                  SERIAL PRIMARY KEY,
    user_id             VARCHAR(50),
    query_text          TEXT NOT NULL,
    query_type          VARCHAR(20),
    results_returned    INTEGER,
    clicked_isbn        VARCHAR(13),
    timestamp           TIMESTAMP DEFAULT NOW()
);

-- ── Availability view ─────────────────────────────────────────────────────────
CREATE OR REPLACE VIEW book_availability AS
SELECT
    b.isbn13,
    b.title,
    COUNT(i.id) AS total_copies,
    COUNT(i.id) FILTER (
        WHERE NOT EXISTS (
            SELECT 1 FROM borrows bo
            WHERE bo.inventory_id = i.id AND bo.status = 'active'
        ) AND i.is_active = TRUE
    ) AS available_copies,
    COUNT(i.id) FILTER (
        WHERE EXISTS (
            SELECT 1 FROM borrows bo
            WHERE bo.inventory_id = i.id AND bo.status = 'active'
        )
    ) AS loaned_copies
FROM books b
JOIN inventory i ON i.isbn13 = b.isbn13
GROUP BY b.isbn13, b.title;
"""

def setup():
    print("Connecting to Neon...")
    conn = psycopg2.connect(DATABASE_URL)
    conn.autocommit = True
    cur = conn.cursor()

    print("Creating schema...")
    cur.execute(SCHEMA_SQL)

    cur.execute("SELECT COUNT(*) FROM books;")
    count = cur.fetchone()[0]

    cur.close()
    conn.close()
    print(f"Schema ready. books table has {count} rows.")

if __name__ == "__main__":
    setup()
