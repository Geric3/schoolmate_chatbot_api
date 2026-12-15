"""Document ingestion and semantic retrieval for institution knowledge."""
import logging
import re
import unicodedata
from typing import Optional

from services import vector_store

log = logging.getLogger(__name__)

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
_STOPWORDS = {
    "a", "au", "aux", "avec", "de", "des", "du", "en", "et", "la", "le", "les",
    "moi", "mon", "ma", "mes", "pour", "un", "une", "je", "veux", "voudrais",
    "donne", "donnez", "montre", "montrez", "affiche", "affichez", "trouve",
    "trouvez", "quel", "quelle", "quels", "quelles", "dans", "sur", "est",
    "bonjour", "bonsoir", "salut", "hello", "hi", "merci", "thanks",
}
_TERM_SYNONYMS = {
    "programme": ("cursus", "curriculum", "maquette pédagogique", "plan de formation"),
    "bts": ("brevet de technicien supérieur",),
    "specialite": ("filière", "option", "parcours", "spécialisation"),
    "specialites": ("filière", "option", "parcours", "spécialisation"),
}
_PHRASE_SYNONYMS = {
    "genie logiciel": (
        "software engineering",
        "ingénierie logicielle",
        "développement logiciel",
    ),
}


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text.lower())
    without_accents = "".join(
        char for char in decomposed if unicodedata.category(char) != "Mn"
    )
    return re.sub(r"[^a-z0-9]+", " ", without_accents).strip()


def _query_terms(query: str) -> list[str]:
    return [
        term for term in _normalize(query).split()
        if len(term) > 1 and term not in _STOPWORDS
    ]


def _query_variants(query: str) -> list[str]:
    """Build a few focused paraphrases for multilingual embedding retrieval."""
    normalized = _normalize(query)
    terms = _query_terms(query)
    compact = " ".join(terms)
    variants = [query, compact]

    for phrase, synonyms in _PHRASE_SYNONYMS.items():
        if phrase in normalized:
            variants.extend(
                re.sub(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])",
                       synonym, compact)
                for synonym in synonyms
            )

    for term in terms:
        synonyms = _TERM_SYNONYMS.get(term, ())
        if synonyms:
            variants.append(
                re.sub(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])",
                       synonyms[0], compact)
            )

    return list(dict.fromkeys(variant.strip() for variant in variants if variant.strip()))[:8]


def _keyword_groups(query: str) -> list[list[str]]:
    """Return query concepts and their equivalents for exact title/content matching."""
    normalized = _normalize(query)
    groups = []
    consumed = set()

    for phrase, synonyms in _PHRASE_SYNONYMS.items():
        aliases = [phrase, *(_normalize(synonym) for synonym in synonyms)]
        matched_alias = next(
            (alias for alias in aliases if alias in normalized),
            None,
        )
        if matched_alias:
            groups.append(aliases)
            consumed.update(matched_alias.split())

    for term in _query_terms(query):
        if term in consumed:
            continue
        equivalents = _TERM_SYNONYMS.get(term, ())
        groups.append([term, *(_normalize(synonym) for synonym in equivalents)])

    return groups


def _search_keyword_chunks(conn, query: str, limit: int = 500) -> list[dict]:
    groups = _keyword_groups(query)
    if not groups:
        return []

    normalized_query = _normalize(query)
    required_groups = [
        group for phrase, synonyms in _PHRASE_SYNONYMS.items()
        if any(alias in normalized_query for alias in
               [phrase, *(_normalize(synonym) for synonym in synonyms)])
        for group in groups
        if group[0] == phrase
    ]
    terms = list(dict.fromkeys(term for group in groups for term in group))
    conditions = " OR ".join(
        "LOWER(d.title) LIKE %s OR LOWER(c.chunk_text) LIKE %s" for _ in terms
    )
    title_conditions = " OR ".join("LOWER(d.title) LIKE %s" for _ in terms)
    params = []
    for term in terms:
        params.extend((f"%{term}%", f"%{term}%"))
    title_params = [f"%{term}%" for term in terms]

    with conn.cursor() as cur:
        cur.execute(
            """SELECT c.id, c.document_id, c.chunk_index, d.title, c.chunk_text
               FROM chatbot_document_chunks c
               JOIN chatbot_documents d ON d.id = c.document_id
               WHERE """ + conditions + f"""
               ORDER BY CASE WHEN ({title_conditions}) THEN 0 ELSE 1 END,
                        d.id DESC, c.chunk_index
               LIMIT %s""",
            [*params, *title_params, limit],
        )
        rows = cur.fetchall()

    results = []
    for row in rows:
        title = _normalize(row["title"] or "")
        text = _normalize(row["chunk_text"] or "")
        matched_groups = [
            group for group in groups
            if any(
                re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", content)
                for term in group
                for content in (title, text)
            )
        ]
        if (
            len(matched_groups) < min(2, len(groups))
            or any(group not in matched_groups for group in required_groups)
        ):
            continue

        title_matches = sum(
            any(
                re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", title)
                for term in group
            )
            for group in matched_groups
        )
        coverage = len(matched_groups) / len(groups)
        score = min(1.0, 0.62 + 0.30 * coverage + 0.08 * title_matches / len(groups))
        results.append({
            "id": row["id"],
            "doc_id": row["document_id"],
            "chunk_index": row["chunk_index"],
            "title": row["title"],
            "text": row["chunk_text"],
            "score": round(score, 3),
        })

    return results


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
    semantic_scores = {}
    try:
        for variant in _query_variants(query):
            matches = vector_store.search_chunks(
                tenant,
                variant,
                limit=max(top_k * 4, top_k),
                score_threshold=min_score,
            )
            for match in matches:
                chunk_id = match["chunk_id"]
                semantic_scores[chunk_id] = max(
                    semantic_scores.get(chunk_id, 0.0), match["score"],
                )
    except vector_store.VectorSearchError:
        log.exception("Semantic document search failed; continuing with keyword matching")

    keyword_chunks = _search_keyword_chunks(conn, query)
    if not semantic_scores and not keyword_chunks:
        return []

    chunk_ids = list(dict.fromkeys([
        *semantic_scores,
        *(chunk["id"] for chunk in keyword_chunks),
    ]))
    score_by_id = dict(semantic_scores)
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

    keyword_by_id = {chunk["id"]: chunk for chunk in keyword_chunks}
    scored = []
    for chunk_id in chunk_ids:
        row = rows_by_id.get(chunk_id)
        if row:
            keyword_score = keyword_by_id.get(chunk_id, {}).get("score", 0.0)
            scored.append({
                "id": row["id"],
                "doc_id": row["document_id"],
                "chunk_index": row["chunk_index"],
                "title": row["title"],
                "text": row["chunk_text"],
                "score": round(max(score_by_id.get(chunk_id, 0.0), keyword_score), 3),
            })

    if scored and relative_min and semantic_scores and not keyword_chunks:
        best = scored[0]["score"]
        scored = [item for item in scored if item["score"] >= best * relative_min]
    return sorted(scored, key=lambda item: item["score"], reverse=True)[:top_k]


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