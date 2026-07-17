from __future__ import annotations

from pydantic import BaseModel, Field, field_serializer


class AnalyzeRequest(BaseModel):
    resume_text: str = Field(min_length=1)
    vacancy_text: str = ""
    user_context: str = ""
    top_k: int = Field(default=5, ge=1, le=20)
    max_new_tokens: int = Field(default=700, ge=100, le=4096)
    temperature: float = Field(default=0.3, ge=0.0, le=1.5)
    relevant_ids: list[str | int] = Field(default_factory=list)


class IndexBuildRequest(BaseModel):
    csv_path: str = "data/raw/vacancies.csv"
    collection_name: str = "vacancies"
    limit: int | None = Field(default=5000, ge=1)
    recreate: bool = True


class ContextItem(BaseModel):
    title: str = ""
    score: float = 0.0
    text: str = ""
    source: str = ""
    role_name: str = ""
    region_name: str = ""
    chunk_id: str | int | None = None


class AnalyzeResponse(BaseModel):
    match_score: int
    summary: str
    strengths: list[str]
    weaknesses: list[str]
    matched_skills: list[str]
    missing_skills: list[str]
    recommendations: dict[str, list[str]]
    rewritten_about: str
    used_context: list[ContextItem]
    warnings: list[str] = []

    @field_serializer("summary")
    def hide_summary(self, _: str) -> str:
        """Keep generated summary internal and omit its text from the frontend payload."""
        return ""
