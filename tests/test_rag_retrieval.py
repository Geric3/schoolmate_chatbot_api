from services import rag_service, vector_store


class FakeCursor:
    def __init__(self, rows):
        self.rows = rows
        self.result = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, query, params):
        if "WHERE c.id IN" in query:
            ids = set(params)
            self.result = [row for row in self.rows if row["id"] in ids]
        else:
            self.result = self.rows

    def fetchall(self):
        return self.result


class FakeConnection:
    def __init__(self, rows):
        self.fake_cursor = FakeCursor(rows)

    def cursor(self):
        return self.fake_cursor


def test_program_query_finds_matching_specialty_and_expands_synonyms(monkeypatch):
    rows = [
        {
            "id": 1,
            "document_id": 10,
            "chunk_index": 0,
            "title": "Programme BTS Génie Logiciel",
            "chunk_text": "Programme de formation de la spécialité génie logiciel.",
        },
        {
            "id": 2,
            "document_id": 11,
            "chunk_index": 0,
            "title": "Programme BTS Comptabilité",
            "chunk_text": "Programme de la spécialité comptabilité.",
        },
    ]
    searched_queries = []

    def search_chunks(tenant, query, limit, score_threshold):
        searched_queries.append(query)
        return []

    monkeypatch.setattr(vector_store, "search_chunks", search_chunks)
    results = rag_service.search_documents(
        FakeConnection(rows), "tenant_a", "Je veux le programme BTS de génie logiciel",
        top_k=12,
    )

    assert [result["id"] for result in results] == [1]
    assert any("programme bts genie logiciel" == query for query in searched_queries)
    assert any("software engineering" in query for query in searched_queries)


def test_lexical_document_search_continues_if_vector_search_fails(monkeypatch):
    row = {
        "id": 1,
        "document_id": 10,
        "chunk_index": 0,
        "title": "Programme BTS Génie Logiciel",
        "chunk_text": "La formation comprend plusieurs unités.",
    }

    def fail_search(*args, **kwargs):
        raise vector_store.VectorSearchError("Qdrant unavailable")

    monkeypatch.setattr(vector_store, "search_chunks", fail_search)
    results = rag_service.search_documents(
        FakeConnection([row]), "tenant_a", "programme BTS génie logiciel",
    )

    assert [result["id"] for result in results] == [1]
