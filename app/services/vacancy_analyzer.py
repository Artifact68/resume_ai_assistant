from __future__ import annotations

from dataclasses import asdict

from app.services.skill_extractor import extract_skills
from app.utils.text_cleaning import clean_text


def analyze_vacancy(text: str, model_pipeline: object | None = None) -> dict[str, object]:
    cleaned = clean_text(text)
    profile = extract_skills(text, model_pipeline, document_type="vacancy")
    lowered = cleaned.casefold()
    requirements = []
    for marker in ["требования", "обязанности", "будет плюсом", "мы ожидаем"]:
        if marker in lowered:
            requirements.append(marker)
    return {"text": cleaned, "requirements_markers": requirements, **asdict(profile)}
