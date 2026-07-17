from __future__ import annotations

from app.services.prompt_builder import build_prompt


class RecommendationGenerator:
    """Qwen2.5-compatible generator with a deterministic local fallback."""

    def __init__(self, model_name: str, load_model: bool = False) -> None:
        self.model_name = model_name
        self._pipeline = None
        if load_model:
            self.load()

    @property
    def loaded(self) -> bool:
        return self._pipeline is not None or not self.model_name

    @property
    def pipeline(self) -> object | None:
        """Expose the loaded Qwen2.5-Instruct pipeline for judge-only calls."""
        return self._pipeline

    def load(self) -> None:
        if self._pipeline is not None:
            return
        try:
            from transformers import pipeline
            self._pipeline = pipeline("text-generation", model=self.model_name, device_map="auto")
        except Exception:
            self._pipeline = None

    def generate(self, resume_text: str, vacancy_text: str, user_context: str, score: dict[str, object], retrieved_context: list[dict[str, object]], max_new_tokens: int = 700, temperature: float = 0.3) -> dict[str, object]:
        prompt = build_prompt(resume_text, vacancy_text, user_context, score, retrieved_context)
        if self._pipeline is not None:
            generated = self._pipeline(prompt, max_new_tokens=max_new_tokens, temperature=temperature, do_sample=temperature > 0)[0]["generated_text"]
            summary = generated[len(prompt):].strip() or generated.strip()
            return self._fallback(score, retrieved_context, summary=summary)
        return self._fallback(score, retrieved_context)

    def _fallback(self, score: dict[str, object], retrieved_context: list[dict[str, object]], summary: str | None = None) -> dict[str, object]:
        missing = score.get("missing_skills", []) or []
        matched = score.get("matched_skills", []) or []
        return {
            "summary": summary or score.get("comment") or "Резюме проанализировано; рекомендации сформированы по найденным навыкам и контексту вакансий.",
            "strengths": [f"В резюме уже отражён навык: {skill}" for skill in matched[:5]] or ["Есть исходный материал для адаптации под выбранную роль."],
            "weaknesses": [f"Не раскрыт или отсутствует важный навык: {skill}" for skill in missing[:5]] or ["Добавьте больше измеримых результатов и конкретики по проектам."],
            "recommendations": {
                "about": ["Укажите целевую роль и 2–3 ключевые технологии, которые реально есть в опыте."],
                "skills": ["Разделите hard skills и soft skills, уберите дубли и слишком общие формулировки."],
                "experience": ["Для каждого опыта добавьте действие, инструмент и измеримый результат."],
                "projects": ["Опишите 2–3 проекта: задача, стек, данные, результат и ссылка на GitHub/демо."],
                "education": ["Оставьте релевантные курсы, дипломные и учебные проекты."],
                "achievements": ["Добавьте цифры: проценты, объёмы данных, сроки, число пользователей или задач."],
            },
            "rewritten_about": "Начинающий специалист, ориентированный на целевую роль, с практикой в релевантных учебных и проектных задачах. В резюме стоит перечислить только подтверждённые навыки и конкретные результаты проектов.",
            "do_not_add": ["Не указывайте навыки из вакансии как освоенные, если у вас нет реального опыта или проекта с ними."],
            "used_context": retrieved_context,
        }
