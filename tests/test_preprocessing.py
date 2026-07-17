from app.rag.chunking import chunk_document, split_text
from app.rag.document_builder import build_vacancy_document, load_vacancy_chunks
from app.utils.parsing import format_salary, parse_list_field
from app.utils.text_cleaning import clean_text


def test_clean_text_removes_html_and_keeps_russian():
    assert clean_text("<p>Python&nbsp;и&nbsp;SQL &quot;аналитик&quot;</p>\n") == 'Python и SQL "аналитик"'


def test_parse_list_field_and_salary():
    assert parse_list_field("[Python, SQL, Python]") == ["Python", "SQL"]
    assert format_salary({"salary_from": "0", "salary_to": "0", "salary_currency": ""}) == "не указана"


def test_build_vacancy_document_handles_missing_values():
    document, metadata = build_vacancy_document({"name": "Аналитик", "description": "<b>SQL</b>", "hard_skills": "[SQL, Python]"})
    assert "Название вакансии: Аналитик" in document
    assert "Описание: SQL" in document
    assert metadata["hard_skills"] == ["SQL", "Python"]


def test_chunking_long_and_short_text():
    short = split_text("Короткое описание вакансии", chunk_size=1000)
    assert short == ["Короткое описание вакансии"]
    chunks = chunk_document("слово " * 500, {"title": "test"}, chunk_size=250, overlap=50, min_size=100)
    assert len(chunks) > 1
    assert all(chunk.text and chunk.metadata["chunk_id"] >= 0 for chunk in chunks)


def test_load_vacancy_chunks_semicolon_csv(tmp_path):
    path = tmp_path / "vacancies.csv"
    path.write_text("name;description;hard_skills\nАналитик;<p>SQL</p>;[SQL, Python]\n", encoding="utf-8")
    chunks = load_vacancy_chunks(path, min_size=10)
    assert len(chunks) == 1
    assert chunks[0].metadata["title"] == "Аналитик"
