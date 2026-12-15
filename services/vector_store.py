"""Local multilingual embeddings and tenant-scoped Qdrant operations."""
from functools import lru_cache
from hashlib import sha256
from threading import Lock
from uuid import NAMESPACE_URL, uuid5

_collection_lock = Lock()
_faq_indexes_ready = False


class VectorSearchError(RuntimeError):
    """Raised when the optional semantic-search backend cannot be queried."""


def _settings():
    from config import settings

    return settings


@lru_cache(maxsize=1)
def _collection_name() -> str:
    model_name = _settings().EMBEDDING_MODEL
    model_suffix = sha256(model_name.encode("utf-8")).hexdigest()[:10]
    return f"schoolmate_document_chunks_{model_suffix}"


@lru_cache(maxsize=1)
def _get_embedding_model():
    from fastembed import TextEmbedding

    settings = _settings()
    return TextEmbedding(
        model_name=settings.EMBEDDING_MODEL,
        cache_dir=settings.EMBEDDING_CACHE_DIR,
    )


@lru_cache(maxsize=1)
def _get_client():
    from qdrant_client import QdrantClient

    settings = _settings()
    return QdrantClient(
        url=settings.QDRANT_URL,
        api_key=settings.QDRANT_API_KEY or None,
        timeout=10,
    )


def _get_qdrant_models():
    from qdrant_client import models

    return models


def _point_id(tenant: str, entity_id: int, kind: str = "document") -> str:
    if kind == "document":
        name = f"schoolmate:{tenant}:{entity_id}"
    elif kind == "faq":
        name = f"schoolmate:{tenant}:faq:{entity_id}"
    else:
        raise ValueError(f"Unsupported vector entity kind: {kind}")
    return str(uuid5(NAMESPACE_URL, name))


def prepare_embedding_model() -> None:
    _get_embedding_model()


def _ensure_collection(vector_size: int) -> None:
    global _faq_indexes_ready
    client = _get_client()
    models = _get_qdrant_models()
    collection_name = _collection_name()
    with _collection_lock:
        if client.collection_exists(collection_name):
            info = client.get_collection(collection_name)
            vectors = info.config.params.vectors
            existing_size = vectors.size if hasattr(vectors, "size") else None
            if existing_size != vector_size:
                raise RuntimeError(
                    "The Qdrant collection uses a different embedding dimension. "
                    "Use a new collection or rebuild its vectors with the configured model."
                )
            if not _faq_indexes_ready:
                client.create_payload_index(
                    collection_name=collection_name,
                    field_name="kind",
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
                client.create_payload_index(
                    collection_name=collection_name,
                    field_name="faq_id",
                    field_schema=models.PayloadSchemaType.INTEGER,
                )
                _faq_indexes_ready = True
            return

        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )
        client.create_payload_index(
            collection_name=collection_name,
            field_name="tenant",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        client.create_payload_index(
            collection_name=collection_name,
            field_name="document_id",
            field_schema=models.PayloadSchemaType.INTEGER,
        )
        client.create_payload_index(
            collection_name=collection_name,
            field_name="kind",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        client.create_payload_index(
            collection_name=collection_name,
            field_name="faq_id",
            field_schema=models.PayloadSchemaType.INTEGER,
        )
        _faq_indexes_ready = True


def upsert_chunks(tenant: str, chunks: list[dict], batch_size: int = 64) -> int:
    if not chunks:
        return 0

    client = _get_client()
    model = _get_embedding_model()
    models = _get_qdrant_models()
    collection_name = _collection_name()
    indexed = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        vectors = [vector.tolist() for vector in model.embed(
            [chunk["chunk_text"] for chunk in batch]
        )]
        if len(vectors) != len(batch):
            raise RuntimeError("The embedding model returned an unexpected number of vectors.")
        _ensure_collection(len(vectors[0]))
        points = [
            models.PointStruct(
                id=_point_id(tenant, int(chunk["id"])),
                vector=vector,
                payload={
                    "tenant": tenant,
                    "kind": "document",
                    "chunk_id": int(chunk["id"]),
                    "document_id": int(chunk["document_id"]),
                },
            )
            for chunk, vector in zip(batch, vectors)
        ]
        client.upsert(collection_name=collection_name, points=points, wait=True)
        indexed += len(points)
    return indexed


def upsert_faqs(tenant: str, faqs: list[dict], batch_size: int = 64) -> int:
    if not faqs:
        return 0

    client = _get_client()
    model = _get_embedding_model()
    models = _get_qdrant_models()
    collection_name = _collection_name()
    indexed = 0
    for start in range(0, len(faqs), batch_size):
        batch = faqs[start:start + batch_size]
        vectors = [vector.tolist() for vector in model.embed(
            [faq["question_key"] for faq in batch]
        )]
        if len(vectors) != len(batch):
            raise RuntimeError("The embedding model returned an unexpected number of vectors.")
        _ensure_collection(len(vectors[0]))
        points = [
            models.PointStruct(
                id=_point_id(tenant, int(faq["id"]), "faq"),
                vector=vector,
                payload={
                    "tenant": tenant,
                    "kind": "faq",
                    "faq_id": int(faq["id"]),
                },
            )
            for faq, vector in zip(batch, vectors)
        ]
        client.upsert(collection_name=collection_name, points=points, wait=True)
        indexed += len(points)
    return indexed


def _search_points(
    tenant: str,
    kind: str,
    query: str,
    limit: int,
    score_threshold: float,
) -> list[dict]:
    if limit <= 0 or not query.strip():
        return []

    try:
        client = _get_client()
        collection_name = _collection_name()
        if not client.collection_exists(collection_name):
            return []

        models = _get_qdrant_models()
        vector = next(_get_embedding_model().embed([query])).tolist()
        _ensure_collection(len(vector))
        result = client.query_points(
            collection_name=collection_name,
            query=vector,
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="tenant",
                        match=models.MatchValue(value=tenant),
                    ),
                    models.FieldCondition(
                        key="kind",
                        match=models.MatchValue(value=kind),
                    ),
                ]
            ),
            limit=limit,
            score_threshold=score_threshold,
            with_payload=True,
        )
        return result.points
    except Exception as exc:
        raise VectorSearchError("Semantic search backend is unavailable.") from exc


def search_chunks(
    tenant: str,
    query: str,
    limit: int,
    score_threshold: float,
) -> list[dict]:
    points = _search_points(tenant, "document", query, limit, score_threshold)
    return [
        {"chunk_id": int(point.payload["chunk_id"]), "score": float(point.score)}
        for point in points
    ]


def search_faqs(
    tenant: str,
    query: str,
    limit: int,
    score_threshold: float,
) -> list[dict]:
    points = _search_points(tenant, "faq", query, limit, score_threshold)
    return [
        {"faq_id": int(point.payload["faq_id"]), "score": float(point.score)}
        for point in points
    ]


def delete_document(tenant: str, document_id: int) -> None:
    client = _get_client()
    collection_name = _collection_name()
    if not client.collection_exists(collection_name):
        return
    models = _get_qdrant_models()
    client.delete(
        collection_name=collection_name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="tenant",
                        match=models.MatchValue(value=tenant),
                    ),
                    models.FieldCondition(
                        key="kind",
                        match=models.MatchValue(value="document"),
                    ),
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id),
                    ),
                ]
            )
        ),
        wait=True,
    )


def delete_faq(tenant: str, faq_id: int) -> None:
    client = _get_client()
    collection_name = _collection_name()
    if not client.collection_exists(collection_name):
        return
    models = _get_qdrant_models()
    client.delete(
        collection_name=collection_name,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="tenant",
                        match=models.MatchValue(value=tenant),
                    ),
                    models.FieldCondition(
                        key="kind",
                        match=models.MatchValue(value="faq"),
                    ),
                    models.FieldCondition(
                        key="faq_id",
                        match=models.MatchValue(value=faq_id),
                    ),
                ]
            )
        ),
        wait=True,
    )
