from types import SimpleNamespace

import pytest

from services import vector_store
from services.continuation_service import is_affirmative, is_negative


def test_semantic_backend_errors_are_wrapped(monkeypatch):
    def fail_client():
        raise ConnectionError("Qdrant unavailable")

    monkeypatch.setattr(vector_store, "_get_client", fail_client)
    with pytest.raises(vector_store.VectorSearchError) as error:
        vector_store.search_chunks("tenant_a", "bonjour", limit=1, score_threshold=0.5)

    assert isinstance(error.value.__cause__, ConnectionError)


def test_semantic_search_uses_tenant_filter_and_score_threshold(monkeypatch):
    class FakeEmbedding:
        def embed(self, texts):
            return iter([SimpleNamespace(tolist=lambda: [0.1, 0.2, 0.3]) for _ in texts])

    class FakeQdrant:
        def query_points(self, **kwargs):
            self.query = kwargs
            point = SimpleNamespace(
                payload={"chunk_id": 17, "faq_id": 23},
                score=0.82,
            )
            return SimpleNamespace(points=[point])

    class FakeModels:
        @staticmethod
        def MatchValue(value):
            return SimpleNamespace(value=value)

        @staticmethod
        def FieldCondition(key, match):
            return SimpleNamespace(key=key, match=match)

        @staticmethod
        def Filter(must):
            return SimpleNamespace(must=must)

    qdrant = FakeQdrant()
    monkeypatch.setattr(vector_store, "_get_client", lambda: qdrant)
    monkeypatch.setattr(vector_store, "_get_embedding_model", lambda: FakeEmbedding())
    monkeypatch.setattr(vector_store, "_get_qdrant_models", lambda: FakeModels)
    monkeypatch.setattr(vector_store, "_ensure_collection", lambda vector_size: None)
    monkeypatch.setattr(vector_store, "_collection_name", lambda: "test_collection")
    qdrant.collection_exists = lambda collection_name: True

    results = vector_store.search_chunks(
        "tenant_school_a",
        "Quel est le coût des études ?",
        limit=5,
        score_threshold=0.45,
    )

    assert results == [{"chunk_id": 17, "score": 0.82}]
    assert qdrant.query["score_threshold"] == 0.45
    tenant_condition = qdrant.query["query_filter"].must[0]
    assert tenant_condition.key == "tenant"
    assert tenant_condition.match.value == "tenant_school_a"
    kind_condition = qdrant.query["query_filter"].must[1]
    assert kind_condition.key == "kind"
    assert kind_condition.match.value == "document"

    faq_results = vector_store.search_faqs(
        "tenant_school_a",
        "Quel est le coût des études ?",
        limit=5,
        score_threshold=0.5,
    )
    assert faq_results == [{"faq_id": 23, "score": 0.82}]
    assert qdrant.query["query_filter"].must[1].match.value == "faq"


def test_vector_point_ids_are_stable_and_tenant_scoped():
    point_id = vector_store._point_id("tenant_school_a", 17)
    assert point_id == vector_store._point_id("tenant_school_a", 17)
    assert point_id != vector_store._point_id("tenant_school_b", 17)
    assert point_id != vector_store._point_id("tenant_school_a", 17, "faq")


def test_upsert_embeds_chunks_and_scopes_payload_to_tenant(monkeypatch):
    class FakeEmbedding:
        def embed(self, texts):
            assert texts == ["Les frais couvrent les études."]
            return iter([SimpleNamespace(tolist=lambda: [0.1, 0.2, 0.3])])

    class FakeModels:
        @staticmethod
        def PointStruct(**kwargs):
            return SimpleNamespace(**kwargs)

    class FakeQdrant:
        def upsert(self, **kwargs):
            self.points = kwargs["points"]

    qdrant = FakeQdrant()
    monkeypatch.setattr(vector_store, "_get_client", lambda: qdrant)
    monkeypatch.setattr(vector_store, "_get_embedding_model", lambda: FakeEmbedding())
    monkeypatch.setattr(vector_store, "_get_qdrant_models", lambda: FakeModels)
    monkeypatch.setattr(vector_store, "_ensure_collection", lambda vector_size: None)
    monkeypatch.setattr(vector_store, "_collection_name", lambda: "test_collection")

    indexed = vector_store.upsert_chunks(
        "tenant_school_a",
        [{"id": 17, "document_id": 9, "chunk_text": "Les frais couvrent les études."}],
    )

    assert indexed == 1
    assert qdrant.points[0].payload == {
        "tenant": "tenant_school_a",
        "kind": "document",
        "chunk_id": 17,
        "document_id": 9,
    }


def test_affirmative_answers():
    for text in ("oui", "Oui !", "yes", "ok", "la suite", "Oui, affiche la suite", "d'accord"):
        assert is_affirmative(text), text


def test_not_affirmative_when_it_is_a_new_question():
    assert not is_affirmative("oui mais quels sont les frais d'inscription ?")
    assert not is_affirmative("non merci")
    assert not is_affirmative("merci")


def test_negative_answers():
    for text in ("non", "Non merci", "no thanks", "merci"):
        assert is_negative(text), text
    assert not is_negative("non je voulais savoir les horaires de la bibliothèque")