"""Document ingestion and semantic retrieval for institution knowledge."""
import logging
import re
from typing import Optional

from services import vector_store

log = logging.getLogger(__name__)

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100


def chunk_text(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - CHUNK_OVERLAP
    return chunks or [text]


def create_document(
    conn,
    tenant: str,
    title: str,
    content: str,
    uploaded_by: Optional[int] = None,
) -> int:
    chunks = chunk_text(content)
    vector_store.prepare_embedding_model()
    conn.begin()
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO chatbot_documents (title, uploaded_by, created_at) VALUES (%s, %s, NOW())",
                (title, uploaded_by),
            )
            document_id = cur.lastrowid
            cur.executemany(
                "INSERT INTO chatbot_document_chunks (document_id, chunk_index, chunk_text) VALUES (%s, %s, %s)",
                [(document_id, i, chunk) for i, chunk in enumerate(chunks)],
            )
            cur.execute(
                """SELECT id, document_id, chunk_index, chunk_text
                   FROM chatbot_document_chunks WHERE document_id = %s
                   ORDER BY chunk_index""",
                (document_id,),
            )
            rows = cur.fetchall()
        vector_store.upsert_chunks(tenant, rows)
        conn.commit()
        return document_id
    except Exception:
        conn.rollback()
        raise


def reindex_documents(conn, tenant: str) -> int:
    with conn.cursor() as cur:
        cur.execute(
            """SELECT id, document_id, chunk_index, chunk_text
               FROM chatbot_document_chunks ORDER BY document_id, chunk_index"""
        )
        rows = cur.fetchall()
    return vector_store.upsert_chunks(tenant, rows)


def list_documents(conn) -> list[dict]:
    with conn.cursor() as cur:
        cur.execute(
            """SELECT d.id, d.title, d.created_at, COUNT(c.id) AS chunk_count
               FROM chatbot_documents d
               LEFT JOIN chatbot_document_chunks c ON c.document_id = d.id
               GROUP BY d.id, d.title, d.created_at
               ORDER BY d.created_at DESC"""
        )
        return cur.fetchall()


def delete_document(conn, tenant: str, document_id: int) -> None:
    vector_store.delete_document(tenant, document_id)
    with conn.cursor() as cur:
        cur.execute("DELETE FROM chatbot_documents WHERE id = %s", (document_id,))


def search_documents(
    conn,
    tenant: str,
    query: str,
    top_k: int = 3,
    min_score: Optional[float] = None,
    relative_min: float = 0.85,
) -> list[dict]:
    if min_score is None:
        from config import settings

        min_score = settings.RAG_MIN_SCORE
    try:
        matches = vector_store.search_chunks(
            tenant,
            query,
            limit=max(top_k * 4, top_k),
            score_threshold=min_score,
        )
    except vector_store.VectorSearchError:
        log.exception("Semantic document search failed; continuing without document context")
        return []
    if not matches:
        return []

    chunk_ids = [match["chunk_id"] for match in matches]
    score_by_id = {match["chunk_id"]: match["score"] for match in matches}
    placeholders = ",".join(["%s"] * len(chunk_ids))
    with conn.cursor() as cur:
        cur.execute(
            """SELECT c.id, c.document_id, c.chunk_index, d.title, c.chunk_text
               FROM chatbot_document_chunks c
               JOIN chatbot_documents d ON d.id = c.document_id
               WHERE c.id IN (""" + placeholders + ")",
            chunk_ids,
        )
        rows_by_id = {row["id"]: row for row in cur.fetchall()}

    scored = []
    for chunk_id in chunk_ids:
        row = rows_by_id.get(chunk_id)
        if row:
            scored.append({
                "id": row["id"],
                "doc_id": row["document_id"],
                "chunk_index": row["chunk_index"],
                "title": row["title"],
                "text": row["chunk_text"],
                "score": round(score_by_id[chunk_id], 3),
            })

    if scored and relative_min:
        best = scored[0]["score"]
        scored = [item for item in scored if item["score"] >= best * relative_min]
    return scored[:top_k]


def get_chunks_by_ids(conn, ids: list[int]) -> list[dict]:
    """Relit des passages précis (suite d'une réponse), dans l'ordre demandé."""
    ids = [int(i) for i in ids]
    if not ids:
        return []
    placeholders = ",".join(["%s"] * len(ids))
    with conn.cursor() as cur:
        cur.execute(
            f"""SELECT c.id, c.document_id, c.chunk_index, d.title, c.chunk_text
                FROM chatbot_document_chunks c JOIN chatbot_documents d ON d.id = c.document_id
                WHERE c.id IN ({placeholders})""",
            ids,
        )
        by_id = {r["id"]: r for r in cur.fetchall()}
    return [
        {"id": i, "doc_id": by_id[i]["document_id"], "chunk_index": by_id[i]["chunk_index"],
         "title": by_id[i]["title"], "text": by_id[i]["chunk_text"], "score": 1.0}
        for i in ids if i in by_id
    ]


def get_document_by_title_fragment(conn, fragment: str) -> Optional[list[dict]]:
    with conn.cursor() as cur:
        cur.execute(
            """SELECT d.title, c.chunk_text FROM chatbot_document_chunks c
               JOIN chatbot_documents d ON d.id = c.document_id
               WHERE d.title LIKE %s ORDER BY c.chunk_index LIMIT 6""",
            (f"%{fragment}%",),
        )
        rows = cur.fetchall()
    return [{"title": r["title"], "text": r["chunk_text"], "score": 1.0} for r in rows] or None