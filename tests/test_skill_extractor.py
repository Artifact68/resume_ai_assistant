from __future__ import annotations

from app.services.resume_analyzer import analyze_resume
from app.services.skill_extractor import extract_sections, extract_skills
from app.services.vacancy_analyzer import analyze_vacancy


class NeverCalledModel:
    def __call__(self, *_: object, **__: object):
        raise AssertionError("The strict section parser must not call the model")


def test_vacancy_extracts_required_hard_and_soft_sections():
    text = """
Название: Junior Python Developer

Требования:
- Python
- FastAPI
PostgreSQL; Docker

Soft skills:
Ответственность
Командная работа

Обязанности:
Разработка внутренних сервисов
"""

    result = extract_skills(text, NeverCalledModel(), document_type="vacancy")

    assert result.hard_skills == ["Python", "FastAPI", "PostgreSQL", "Docker"]
    assert result.soft_skills == ["Ответственность", "Командная работа"]
    assert result.warnings == []


def test_resume_supports_markdown_headings_and_comma_separated_skills():
    text = """
# Резюме

**Навыки:**
Python, SQL, FastAPI
Git

### Soft skills:
Ответственность, Внимательность
Умение задавать вопросы

## Опыт работы:
Учебные backend-проекты
"""

    result = extract_skills(text, document_type="resume")

    assert result.hard_skills == ["Python", "SQL", "FastAPI", "Git"]
    assert result.soft_skills == [
        "Ответственность",
        "Внимательность",
        "Умение задавать вопросы",
    ]
    assert result.warnings == []


def test_inline_section_content_is_supported():
    text = """
Требования: Python, FastAPI, PostgreSQL
Soft skills: Ответственность; Готовность учиться
Условия: удалённая работа
"""

    result = extract_skills(text, document_type="vacancy")

    assert result.hard_skills == ["Python", "FastAPI", "PostgreSQL"]
    assert result.soft_skills == ["Ответственность", "Готовность учиться"]


def test_known_next_heading_stops_skill_section():
    text = """
Требования:
Python
Docker
Обязанности:
Разработка API
Исправление ошибок
Soft skills:
Внимательность
Условия:
Полная занятость
"""

    result = extract_skills(text, document_type="vacancy")

    assert result.hard_skills == ["Python", "Docker"]
    assert result.soft_skills == ["Внимательность"]
    assert "Разработка API" not in result.hard_skills
    assert "Полная занятость" not in result.soft_skills


def test_category_prefixes_are_removed_but_values_are_kept():
    text = """
Навыки:
Языки программирования: Python, Java
Фреймворки: FastAPI; Spring Boot
Базы данных: PostgreSQL
Soft skills:
Командная работа
"""

    result = extract_skills(text, document_type="resume")

    assert result.hard_skills == [
        "Python",
        "Java",
        "FastAPI",
        "Spring Boot",
        "PostgreSQL",
    ]
    assert result.soft_skills == ["Командная работа"]


def test_duplicate_skills_are_removed_case_insensitively():
    text = """
Навыки:
Python
python
 PYTHON
Soft skills:
Ответственность
ответственность
"""

    result = extract_skills(text, document_type="resume")

    assert result.hard_skills == ["Python"]
    assert result.soft_skills == ["Ответственность"]


def test_missing_required_sections_produce_clear_warnings():
    result = extract_skills(
        "Опыт работы:\nРазрабатывал backend-сервисы.",
        document_type="resume",
    )

    assert result.hard_skills == []
    assert result.soft_skills == []
    assert '«Навыки:»' in result.warnings[0]
    assert '«Soft skills:»' in result.warnings[1]


def test_empty_section_produces_empty_section_warning():
    result = extract_skills(
        "Навыки:\nSoft skills:\nОпыт работы:\nУчебный проект",
        document_type="resume",
    )

    assert len(result.warnings) == 2
    assert "найден, но не содержит навыков" in result.warnings[0]
    assert "найден, но не содержит навыков" in result.warnings[1]


def test_resume_does_not_treat_vacancy_heading_as_resume_skills():
    result = extract_skills(
        "Требования:\nPython\nSoft skills:\nОтветственность",
        document_type="resume",
    )

    assert result.hard_skills == []
    assert result.soft_skills == ["Ответственность"]
    assert any("Навыки:" in warning for warning in result.warnings)


def test_extract_sections_preserves_lines_before_parsing_items():
    hard_lines, soft_lines, found = extract_sections(
        "Навыки:\n- Python\n- FastAPI\nSoft skills:\n- Внимательность",
        document_type="resume",
    )

    assert hard_lines == ["- Python", "- FastAPI"]
    assert soft_lines == ["- Внимательность"]
    assert found == {"hard": True, "soft": True}


def test_analyzers_pass_original_multiline_text_to_parser():
    resume = analyze_resume(
        "Навыки:\nPython\nFastAPI\nSoft skills:\nОтветственность"
    )
    vacancy = analyze_vacancy(
        "Требования:\nPython\nPostgreSQL\nSoft skills:\nВнимательность"
    )

    assert resume["hard_skills"] == ["Python", "FastAPI"]
    assert resume["soft_skills"] == ["Ответственность"]
    assert vacancy["hard_skills"] == ["Python", "PostgreSQL"]
    assert vacancy["soft_skills"] == ["Внимательность"]
