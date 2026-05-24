"""DB connection helpers for the corpus_pipeline neurosurgery corpus."""
from __future__ import annotations

import os

import psycopg
from pgvector.psycopg import register_vector

DEFAULT_URL = os.environ.get(
    "CORPUS_DB_URL",
    "postgresql://corpus_pipeline:corpus_pipeline@127.0.0.1:5432/corpus_pipeline",
)

INCLUDED_WITH_EMBEDDING = """
inclusion_status = 'included'
AND abstract IS NOT NULL
AND length(abstract) > 200
AND embedding_biobert IS NOT NULL
""".strip()


def connect(url: str = DEFAULT_URL, statement_timeout_ms: int = 1_800_000) -> psycopg.Connection:
    conn = psycopg.connect(url, connect_timeout=10, options=f"-c statement_timeout={statement_timeout_ms}")
    register_vector(conn)
    return conn
