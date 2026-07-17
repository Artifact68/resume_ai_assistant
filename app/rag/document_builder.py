from __future__ import annotations

from pathlib import Path

from app.rag.chunking import TextChunk, chunk_document
from app.utils.parsing import format_salary, parse_list_field, read_csv_rows
from app.utils.text_cleaning import clean_text, compact_list

REQUIRED_COLUMNS = {"name", "description"}

FIELD_LABELS = [
    ("name", "Название вакансии"),
    ("role_name", "Профессиональная роль"),
    ("description", "Описание"),
    ("experience", "Требуемый опыт"),
    ("schedule_label", "График работы"),
    ("employment_label", "Тип занятости"),
    ("region_name", "Регион"),
    ("employer_name", "Работодатель"),
    ("employer_industry_name", "Отрасль"),
    ("data_source", "Источник"),
    ("date_published", "Дата публикации"),
]


def build_vacancy_document(row: dict[str, object]) -> tuple[str, dict[str, object]]:
    skills = compact_list(parse_list_field(row.get("skills")))
    hard_skills = compact_list(parse_list_field(row.get("hard_skills")))
    soft_skills = compact_list(parse_list_field(row.get("soft_skills")))

    lines: list[str] = []
    for key, label in FIELD_LABELS:
        value = clean_text(row.get(key)) or "не указано"
        lines.append(f"{label}: {value}")
    lines.insert(9, f"Зарплата: {format_salary(row)}")
    lines.extend(
        [
            f"Навыки: {', '.join(skills) if skills else 'не указано'}",
            f"Hard skills: {', '.join(hard_skills) if hard_skills else 'не указано'}",
            f"Soft skills: {', '.join(soft_skills) if soft_skills else 'не указано'}",
        ]
    )
    metadata = {
        "source": "vacancies_csv",
        "vacancy_id": clean_text(row.get("v_id")) or clean_text(row.get("id")),
        "title": clean_text(row.get("name")),
        "role_name": clean_text(row.get("role_name")),
        "employer_name": clean_text(row.get("employer_name")),
        "region_name": clean_text(row.get("region_name")),
        "data_source": clean_text(row.get("data_source")),
        "date_published": clean_text(row.get("date_published")),
        "skills": skills,
        "hard_skills": hard_skills,
        "soft_skills": soft_skills,
    }
    return "\n".join(lines), metadata


def load_vacancy_chunks(path: str | Path, limit: int | None = None, chunk_size: int = 1000, overlap: int = 150, min_size: int = 120) -> list[TextChunk]:
    rows = list(read_csv_rows(path, limit=limit))
    if not rows:
        return []
    missing = REQUIRED_COLUMNS.difference(rows[0].keys())
    if missing:
        raise ValueError(f"В CSV отсутствуют обязательные колонки: {', '.join(sorted(missing))}")
    chunks: list[TextChunk] = []
    for row in rows:
        document, metadata = build_vacancy_document(row)
        chunks.extend(chunk_document(document, metadata, chunk_size=chunk_size, overlap=overlap, min_size=min_size))
    return chunks
