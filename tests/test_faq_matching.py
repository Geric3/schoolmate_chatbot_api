"""La FAQ saisie par l'admin doit être retrouvée même si l'utilisateur écrit autrement."""
from services import faq_service, vector_store


class _Cur:
    def __init__(self, rows): self.rows = rows
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def execute(self, *a, **k): pass
    def fetchall(self): return self.rows


class _Conn:
    def __init__(self, rows): self.rows = rows
    def cursor(self): return _Cur(self.rows)


FAQS = [
    {"id": 1, "question_key": "Quels sont les horaires d'ouverture de l'institut ?", "answer": "8h-17h", "lang": "fr"},
    {"id": 2, "question_key": "frais inscription", "answer": "30 000 F", "lang": "fr"},
]


def _use_lexical_fallback(monkeypatch):
    monkeypatch.setattr(vector_store, "search_faqs", lambda *args, **kwargs: [])


def test_full_question_matches_itself(monkeypatch):
    _use_lexical_fallback(monkeypatch)
    hit = faq_service.find_best_faq(
        _Conn(FAQS), "tenant_a", "Quels sont les horaires d'ouverture de l'institut ?", "fr", 0.5,
    )
    assert hit and hit["id"] == 1


def test_short_keyword_finds_long_faq(monkeypatch):
    _use_lexical_fallback(monkeypatch)
    hit = faq_service.find_best_faq(_Conn(FAQS), "tenant_a", "horaires", "fr", 0.5)
    assert hit and hit["id"] == 1


def test_accents_and_plurals_are_ignored(monkeypatch):
    _use_lexical_fallback(monkeypatch)
    hit = faq_service.find_best_faq(_Conn(FAQS), "tenant_a", "horaire d ouverture", "fr", 0.5)
    assert hit and hit["id"] == 1


def test_long_message_containing_keywords_matches(monkeypatch):
    _use_lexical_fallback(monkeypatch)
    hit = faq_service.find_best_faq(
        _Conn(FAQS), "tenant_a",
        "Bonjour, je voudrais connaitre les frais d'inscription svp", "fr", 0.5,
    )
    assert hit and hit["id"] == 2


def test_other_language_session_still_finds_faq(monkeypatch):
    _use_lexical_fallback(monkeypatch)
    hit = faq_service.find_best_faq(_Conn(FAQS), "tenant_a", "frais inscription", "en", 0.5)
    assert hit and hit["id"] == 2


def test_semantic_match_finds_faq_with_synonymous_wording(monkeypatch):
    monkeypatch.setattr(
        vector_store,
        "search_faqs",
        lambda tenant, query, limit, score_threshold: [
            {"faq_id": 2, "score": 0.76}
        ],
    )
    hit = faq_service.find_best_faq(
        _Conn(FAQS), "tenant_a", "Quel budget prévoir pour étudier ?", "fr", 0.5,
    )
    assert hit and hit["id"] == 2
    assert hit["answer"] == "30 000 F"


def test_new_faq_question_is_added_to_vector_index(monkeypatch):
    indexed = []
    monkeypatch.setattr(faq_service.vector_store, "prepare_embedding_model", lambda: None)
    monkeypatch.setattr(
        faq_service.vector_store,
        "upsert_faqs",
        lambda tenant, rows: indexed.extend((tenant, row) for row in rows) or len(rows),
    )

    class WriteCursor:
        lastrowid = 31
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def execute(self, query, params): pass

    class WriteConn:
        def begin(self): pass
        def cursor(self): return WriteCursor()
        def commit(self): pass
        def rollback(self): raise AssertionError("Creation should not roll back")

    faq_id = faq_service.create_faq(
        WriteConn(), "tenant_a", "Frais de scolarité", "Réponse", "fr",
    )
    assert faq_id == 31
    assert indexed == [("tenant_a", {"id": 31, "question_key": "Frais de scolarité"})]


def test_unrelated_question_returns_nothing(monkeypatch):
    _use_lexical_fallback(monkeypatch)
    assert faq_service.find_best_faq(
        _Conn(FAQS), "tenant_a", "donne moi une recette de cuisine", "fr", 0.5,
    ) is None


def test_semantic_search_failure_falls_back_to_lexical_matching(monkeypatch):
    def fail_search(*args, **kwargs):
        raise vector_store.VectorSearchError("Qdrant unavailable")

    monkeypatch.setattr(vector_store, "search_faqs", fail_search)
    hit = faq_service.find_best_faq(
        _Conn(FAQS), "tenant_a", "horaires", "fr", 0.5,
    )
    assert hit and hit["id"] == 1