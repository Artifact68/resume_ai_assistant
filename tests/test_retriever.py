from app.rag.chunking import TextChunk
from app.rag.embeddings import EmbeddingModel
from app.rag.qdrant_client import QdrantVectorStore
from app.services.retriever import VacancyRetriever


def test_retriever_memory_fallback_returns_context():
    embeddings = EmbeddingModel("missing-local-test-model")
    store = QdrantVectorStore("http://127.0.0.1:1", "test", embeddings.vector_size)
    retriever = VacancyRetriever(embeddings, store)
    chunks = [TextChunk("Python SQL pandas вакансия аналитика данных", {"title": "Аналитик", "data_source": "test", "chunk_id": 0})]
    assert retriever.index(chunks) == 1
    hits = retriever.search("Python SQL", top_k=1)
    assert hits[0]["title"] == "Аналитик"


def test_qdrant_batch_helper_splits_payloads():
    from app.rag.qdrant_client import iter_batches

    assert [list(batch) for batch in iter_batches(list(range(5)), 2)] == [[0, 1], [2, 3], [4]]


def test_retriever_indexes_in_embedding_batches():
    class CountingEmbeddings(EmbeddingModel):
        def __init__(self):
            super().__init__("missing-local-test-model")
            self.calls = []

        def encode(self, texts):
            values = list(texts)
            self.calls.append(len(values))
            return [[1.0, 0.0] for _ in values]

    embeddings = CountingEmbeddings()
    store = QdrantVectorStore("http://127.0.0.1:1", "test", 2)
    retriever = VacancyRetriever(embeddings, store)
    chunks = [TextChunk(f"Python SQL вакансия аналитика данных номер {idx}", {"title": str(idx)}) for idx in range(5)]
    assert retriever.index(chunks, batch_size=2) == 5
    assert embeddings.calls == [2, 2, 1]
    assert store.count() == 5


def test_qdrant_store_uses_query_points_when_search_method_is_missing():
    class Point:
        score = 0.91
        payload = {"title": "Аналитик", "text": "Python SQL pandas вакансия аналитика данных"}

    class Response:
        points = [Point()]

    class QueryOnlyClient:
        def __init__(self):
            self.received_query = None

        def get_collections(self):
            return []

        def collection_exists(self, collection_name):
            return True

        def query_points(self, collection_name, query, limit, with_payload):
            self.received_query = query
            assert collection_name == "vacancies"
            assert limit == 1
            assert with_payload is True
            return Response()

    store = QdrantVectorStore("http://localhost:6333", "vacancies", 2)
    client = QueryOnlyClient()
    store._client = client

    hits = store.search([1.0, 0.0], top_k=1)

    assert client.received_query == [1.0, 0.0]
    assert hits == [{"score": 0.91, "title": "Аналитик", "text": "Python SQL pandas вакансия аналитика данных"}]




def test_ragas_metrics_and_judge_are_bounded():
    from app.services.metrics import llm_judge_3tuple, ragas_answer_relevancy, ragas_context_precision, ragas_faithfulness

    query = "python sql анализ данных"
    contexts = [
        {"text": "Требования: Python, SQL, pandas, визуализация данных"},
        {"text": "Вакансия backend java"},
    ]
    answer = "Релевантно усилить Python SQL и анализ данных"

    faith = ragas_faithfulness(answer, contexts, judge_pipeline=None)
    rel = ragas_answer_relevancy(query, answer, judge_pipeline=None, n_questions=3)
    precision = ragas_context_precision(query, contexts, judge_pipeline=None)
    judge = llm_judge_3tuple(query, answer, contexts)

    assert 0.0 <= faith <= 1.0
    assert 0.0 <= rel <= 1.0
    assert 0.0 <= precision <= 1.0
    assert 1 <= int(judge["score"]) <= 5
    assert judge["source"] in {"llm", "fallback"}
