from __future__ import annotations

from dataclasses import asdict

from app.services.skill_extractor import extract_skills
from app.utils.text_cleaning import clean_text


def analyze_resume(text: str, model_pipeline: object | None = None) -> dict[str, object]:
    cleaned = clean_text(text)
    profile = extract_skills(text, model_pipeline, document_type="resume")
    sections = {
        "has_experience": any(word in cleaned.casefold() for word in ["опыт", "работал", "стажировка"]),
        "has_projects": any(word in cleaned.casefold() for word in ["проект", "github", "портфолио"]),
        "has_education": any(word in cleaned.casefold() for word in ["образование", "университет", "институт", "курс"]),
        "has_metrics": bool(__import__("re").search(r"\d+\s*(%|процент|раз|руб|пользовател|строк)", cleaned.casefold())),
    }
    return {"text": cleaned, "sections": sections, **asdict(profile)}
