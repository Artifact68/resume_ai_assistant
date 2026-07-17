from __future__ import annotations

SYSTEM_PROMPT = """Ты — помощник по улучшению резюме для русскоязычного рынка труда.
Не выдумывай опыт, которого нет в резюме. Не добавляй навыки так, будто пользователь ими уже владеет.
Если важный навык отсутствует, укажи его как пробел. Давай конкретные рекомендации и отвечай структурированно."""


def build_prompt(resume_text: str, vacancy_text: str, user_context: str, score: dict[str, object], retrieved_context: list[dict[str, object]]) -> str:
    context = "\n\n".join(
        f"[{idx + 1}] {item.get('title') or 'Вакансия'}; score={item.get('score')}: {item.get('text', '')[:900]}"
        for idx, item in enumerate(retrieved_context)
    ) or "Контекст не найден."
    return f"""{SYSTEM_PROMPT}

РЕЗЮМЕ:
{resume_text}

ВАКАНСИЯ:
{vacancy_text or 'Не передана'}

ДОПОЛНИТЕЛЬНЫЙ КОНТЕКСТ:
{user_context or 'Не передан'}

MATCH-SCORE: {score.get('match_score')}
СОВПАВШИЕ НАВЫКИ: {', '.join(score.get('matched_skills', []) or []) or 'нет'}
НЕДОСТАЮЩИЕ НАВЫКИ: {', '.join(score.get('missing_skills', []) or []) or 'нет'}

RAG-КОНТЕКСТ:
{context}

Сформируй JSON с полями: summary, strengths, weaknesses, recommendations, rewritten_about, do_not_add."""
