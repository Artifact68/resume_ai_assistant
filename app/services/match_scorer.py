from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from app.utils.text_cleaning import compact_list


MAX_SEMANTIC_TEXT_CHARS = 12_000


def prepare_text_for_semantic_score(text: Any, max_chars: int = MAX_SEMANTIC_TEXT_CHARS) -> str:
    """Prepare resume/vacancy text for embedding-based semantic scoring."""
    if not text:
        return ""

    prepared = " ".join(str(text).split()).strip()

    if max_chars > 0 and len(prepared) > max_chars:
        prepared = prepared[:max_chars]

    return prepared


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Calculate cosine similarity for two vectors."""
    if not vec_a or not vec_b:
        return 0.0

    if len(vec_a) != len(vec_b):
        raise ValueError(f"Embedding vectors have different sizes: {len(vec_a)} and {len(vec_b)}")

    dot_product = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(float(a) * float(a) for a in vec_a))
    norm_b = math.sqrt(sum(float(b) * float(b) for b in vec_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def calculate_embedding_semantic_score(resume_text: str, vacancy_text: str, embedding_model) -> float:
    """Calculate semantic_score using resume/vacancy embeddings and cosine similarity."""
    resume_text = prepare_text_for_semantic_score(resume_text)
    vacancy_text = prepare_text_for_semantic_score(vacancy_text)

    if not resume_text or not vacancy_text:
        return 0.0

    if embedding_model is None:
        raise ValueError("Embedding model is not provided")

    vectors = embedding_model.encode([resume_text, vacancy_text])

    if len(vectors) != 2:
        raise ValueError("Embedding model must return two vectors")

    similarity = cosine_similarity(vectors[0], vectors[1])
    semantic_score = max(0.0, min(1.0, similarity)) * 100

    return round(semantic_score, 2)


def calculate_match_score(
    resume_analysis: dict[str, object],
    vacancy_analysis: dict[str, object],
    embedding_model=None,
) -> dict[str, object]:
    resume_hard = set(resume_analysis.get("hard_skills", []) or [])
    vacancy_hard = set(vacancy_analysis.get("hard_skills", []) or [])
    resume_soft = set(resume_analysis.get("soft_skills", []) or [])
    vacancy_soft = set(vacancy_analysis.get("soft_skills", []) or [])

    warnings: list[str] = []
    if not vacancy_analysis.get("text"):
        warnings.append("Текст вакансии не передан: match-score рассчитан только по найденному RAG-контексту и навыкам резюме.")
    if not vacancy_hard and vacancy_analysis.get("text"):
        warnings.append("В вакансии не удалось выделить явные hard skills, поэтому score может быть занижен.")

    matched_hard = sorted(resume_hard & vacancy_hard)
    missing_hard = sorted(vacancy_hard - resume_hard)
    matched_soft = sorted(resume_soft & vacancy_soft)
    missing_soft = sorted(vacancy_soft - resume_soft)

    if vacancy_hard:
        hard_score = len(matched_hard) / len(vacancy_hard) * 100
    else:
        hard_score = 0.0
    soft_score = len(matched_soft) / len(vacancy_soft) * 100 if vacancy_soft else 0.0

    try:
        semantic_score = calculate_embedding_semantic_score(
            resume_text=str(resume_analysis.get("text") or ""),
            vacancy_text=str(vacancy_analysis.get("text") or ""),
            embedding_model=embedding_model,
        )
    except Exception as exc:
        semantic_score = 0.0
        warnings.append(f"Semantic score calculation failed: {exc}")

    score = round(0.7 * hard_score + 0.2 * semantic_score + 0.1 * soft_score)
    score = max(0, min(100, score))

    return {
        "match_score": score,
        "hard_score": round(hard_score, 2),
        "soft_score": round(soft_score, 2),
        "semantic_score": round(semantic_score, 2),
        "matched_skills": compact_list(matched_hard + matched_soft),
        "missing_skills": compact_list(missing_hard + missing_soft),
        "comment": _comment(score, missing_hard),
        "warnings": warnings,
    }


def _comment(score: int, missing: list[str]) -> str:
    if score >= 75:
        return "Резюме хорошо закрывает ключевые требования, но его стоит усилить конкретными результатами."
    if score >= 45:
        missed = ", ".join(missing[:3]) if missing else "часть требований"
        return f"Резюме частично соответствует вакансии; стоит доработать пробелы: {missed}."
    return "Соответствие низкое или требования не выделены: адаптируйте навыки, проекты и опыт под целевую роль."
