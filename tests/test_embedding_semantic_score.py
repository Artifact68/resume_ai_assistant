from app.services.match_scorer import (
    calculate_embedding_semantic_score,
    calculate_match_score,
    prepare_text_for_semantic_score,
)


class FakeEmbeddingModel:
    def encode(self, texts):
        vectors = []

        for text in texts:
            lowered = text.casefold()

            if "python" in lowered or "fastapi" in lowered or "backend" in lowered:
                vectors.append([1.0, 0.0, 0.0])
            elif "java" in lowered or "spring" in lowered or "kafka" in lowered:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])

        return vectors


class BrokenEmbeddingModel:
    def encode(self, texts):
        raise RuntimeError("model error")


def test_prepare_text_for_semantic_score_removes_extra_spaces():
    text = "  Python\n\n FastAPI     PostgreSQL  "

    result = prepare_text_for_semantic_score(text)

    assert result == "Python FastAPI PostgreSQL"


def test_semantic_score_returns_number_from_0_to_100():
    model = FakeEmbeddingModel()

    score = calculate_embedding_semantic_score(
        resume_text="Python FastAPI backend",
        vacancy_text="Python backend developer",
        embedding_model=model,
    )

    assert 0 <= score <= 100


def test_semantic_score_is_zero_for_empty_resume_text():
    model = FakeEmbeddingModel()

    score = calculate_embedding_semantic_score(
        resume_text="",
        vacancy_text="Python backend developer",
        embedding_model=model,
    )

    assert score == 0.0


def test_semantic_score_is_zero_for_empty_vacancy_text():
    model = FakeEmbeddingModel()

    score = calculate_embedding_semantic_score(
        resume_text="Python backend developer",
        vacancy_text="",
        embedding_model=model,
    )

    assert score == 0.0


def test_same_domain_texts_have_high_semantic_score():
    model = FakeEmbeddingModel()

    score = calculate_embedding_semantic_score(
        resume_text="Python FastAPI backend",
        vacancy_text="Python backend developer",
        embedding_model=model,
    )

    assert score == 100.0


def test_different_domain_texts_have_lower_semantic_score():
    model = FakeEmbeddingModel()

    score = calculate_embedding_semantic_score(
        resume_text="Python FastAPI backend",
        vacancy_text="Java Spring Kafka",
        embedding_model=model,
    )

    assert score == 0.0


def test_calculate_match_score_uses_embedding_semantic_score():
    model = FakeEmbeddingModel()

    resume_analysis = {
        "text": "Python FastAPI backend",
        "hard_skills": [],
        "soft_skills": [],
    }

    vacancy_analysis = {
        "text": "Python backend developer",
        "hard_skills": [],
        "soft_skills": [],
    }

    result = calculate_match_score(
        resume_analysis=resume_analysis,
        vacancy_analysis=vacancy_analysis,
        embedding_model=model,
    )

    assert result["semantic_score"] == 100.0
    assert result["match_score"] == 20


def test_hard_score_and_soft_score_logic_stays_the_same():
    model = FakeEmbeddingModel()

    resume_analysis = {
        "text": "Python backend командная работа",
        "hard_skills": ["Python"],
        "soft_skills": ["командная работа"],
    }

    vacancy_analysis = {
        "text": "Python backend developer",
        "hard_skills": ["Python", "SQL"],
        "soft_skills": ["командная работа", "ответственность"],
    }

    result = calculate_match_score(
        resume_analysis=resume_analysis,
        vacancy_analysis=vacancy_analysis,
        embedding_model=model,
    )

    assert result["hard_score"] == 50.0
    assert result["soft_score"] == 50.0
    assert result["semantic_score"] == 100.0
    assert result["match_score"] == 60


def test_embedding_error_adds_warning_but_does_not_break_match_score():
    model = BrokenEmbeddingModel()

    resume_analysis = {
        "text": "Python FastAPI backend",
        "hard_skills": ["Python"],
        "soft_skills": [],
    }

    vacancy_analysis = {
        "text": "Python backend developer",
        "hard_skills": ["Python"],
        "soft_skills": [],
    }

    result = calculate_match_score(
        resume_analysis=resume_analysis,
        vacancy_analysis=vacancy_analysis,
        embedding_model=model,
    )

    assert result["semantic_score"] == 0.0
    assert result["match_score"] == 70
    assert result["warnings"]
    assert "Semantic score calculation failed" in result["warnings"][-1]
