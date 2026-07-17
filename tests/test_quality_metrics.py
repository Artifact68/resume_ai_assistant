from __future__ import annotations

import pytest

from app.api.schemas import AnalyzeResponse
from app.services.metrics import evaluate_faithfulness, mean_recall_at_k, ragas_faithfulness, recall_at_k


class FakeQwenJudge:
    def __call__(self, prompt: str, **_: object):
        if "Раздели ответ на отдельные фактические утверждения" in prompt:
            completion = (
                '{"claims": ['
                '"Кандидат владеет Python", '
                '"Кандидат владеет Docker", '
                '"Кандидат имеет три года коммерческого опыта"'
                "]}"
            )
        elif "Кандидат владеет Python" in prompt:
            completion = '{"supported": 1, "explanation": "Python указан в контексте"}'
        elif "Кандидат владеет Docker" in prompt:
            completion = '{"supported": 1, "explanation": "Docker указан в контексте"}'
        else:
            completion = '{"supported": 0, "explanation": "Стаж не указан в контексте"}'
        return [{"generated_text": prompt + completion}]


class FakeRetriever:
    def search(self, query: str, top_k: int):
        results = {
            "python": [
                {"chunk_id": "chunk_12"},
                {"chunk_id": "chunk_7"},
                {"chunk_id": "chunk_18"},
            ],
            "java": [
                {"chunk_id": "chunk_30"},
                {"chunk_id": "chunk_31"},
            ],
        }
        return results.get(query, [])[:top_k]


def test_faithfulness_uses_claim_level_qwen_judging():
    result = evaluate_faithfulness(
        answer="Кандидат владеет Python и Docker. Кандидат имеет три года коммерческого опыта.",
        contexts=[{"text": "В резюме указаны Python и Docker."}],
        judge_pipeline=FakeQwenJudge(),
    )

    assert result["source"] == "qwen_judge"
    assert result["supported_count"] == 2
    assert result["claims_count"] == 3
    assert result["faithfulness"] == pytest.approx(2 / 3)
    assert [item["supported"] for item in result["results"]] == [1, 1, 0]


def test_faithfulness_wrapper_returns_fraction():
    value = ragas_faithfulness(
        answer="Кандидат владеет Python и Docker.",
        contexts=[{"text": "В резюме указаны Python и Docker."}],
        judge_pipeline=FakeQwenJudge(),
    )

    assert 0.0 <= value <= 1.0


def test_recall_at_k_uses_relevant_and_retrieved_chunk_ids():
    result = recall_at_k(
        relevant_ids=["chunk_12", "chunk_18", "chunk_25"],
        contexts=[
            {"chunk_id": "chunk_12"},
            {"chunk_id": "chunk_7"},
            {"chunk_id": "chunk_18"},
            {"chunk_id": "chunk_30"},
            {"chunk_id": "chunk_41"},
        ],
    )

    assert result["evaluated"] is True
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["found_count"] == 2
    assert result["relevant_count"] == 3
    assert result["found_ids"] == ["chunk_12", "chunk_18"]
    assert result["missing_ids"] == ["chunk_25"]


def test_recall_is_not_evaluated_without_ground_truth_ids():
    result = recall_at_k([], [{"chunk_id": "chunk_12"}])

    assert result["evaluated"] is False
    assert result["recall"] == 0.0


def test_mean_recall_at_k_averages_labelled_queries():
    value = mean_recall_at_k(
        test_queries=[
            {"text": "python", "relevant_ids": ["chunk_12", "chunk_18", "chunk_25"]},
            {"text": "java", "relevant_ids": ["chunk_30", "chunk_99"]},
        ],
        retriever=FakeRetriever(),
        k=5,
    )

    assert value == pytest.approx(((2 / 3) + (1 / 2)) / 2)


def test_summary_is_hidden_in_serialized_response():
    response = AnalyzeResponse(
        match_score=71,
        summary="Текст, который не должен попасть на фронтенд",
        strengths=[],
        weaknesses=[],
        matched_skills=[],
        missing_skills=[],
        recommendations={},
        rewritten_about="",
        used_context=[],
        warnings=[],
    )

    assert response.model_dump()["summary"] == ""
