"""Tests unitaires de fonctions pures (aucune dépendance externe)."""
from services import rag_service, vector_store
from services.faq_service import _tokenize
from services.rag_service import chunk_text


def test_chunk_text_short_text_is_one_chunk():
    assert chunk_text("bonjour tout le monde") == ["bonjour tout le monde"]


def test_chunk_text_long_text_is_split_with_limit():
    chunks = chunk_text("a" * 2000)
    assert len(chunks) > 1
    assert all(len(c) <= 700 for c in chunks)


def test_faq_tokenizer_drops_stopwords():
    tokens = _tokenize("Comment payer la scolarité", "fr")
    assert "payer" in tokens
    assert "comment" not in tokens


def test_document_search_failure_falls_back_without_context(monkeypatch):
    def fail_search(*args, **kwargs):
        raise vector_store.VectorSearchError("Qdrant unavailable")

    monkeypatch.setattr(vector_store, "search_chunks", fail_search)
    assert rag_service.search_documents(None, "tenant_a", "bonjour") == []