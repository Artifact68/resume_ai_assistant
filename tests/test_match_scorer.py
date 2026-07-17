from app.services.match_scorer import calculate_match_score
from app.services.resume_analyzer import analyze_resume
from app.services.vacancy_analyzer import analyze_vacancy


class FakeSkillModel:
    def __call__(self, prompt: str, **kwargs: object):
        skills = [
            {"name": "Python", "evidence": "Python"},
            {"name": "SQL", "evidence": "SQL"},
            {"name": "pandas", "evidence": "pandas"},
        ]
        if "Power BI" in prompt:
            skills.append({"name": "Power BI", "evidence": "Power BI"})
        import json

        completion = json.dumps(
            {"hard_skills": skills, "soft_skills": [], "target_role": ""},
            ensure_ascii=False,
        )
        return [{"generated_text": prompt + completion}]


def test_matching_skills_give_high_score():
    model = FakeSkillModel()
    resume = analyze_resume("Python SQL pandas", model_pipeline=model)
    vacancy = analyze_vacancy("Требования: Python, SQL, pandas, Power BI", model_pipeline=model)
    result = calculate_match_score(resume, vacancy)
    assert result["match_score"] >= 50
    assert "Python" in result["matched_skills"]
    assert "Power BI" in result["missing_skills"]


def test_empty_vacancy_warns_and_low_score():
    result = calculate_match_score(analyze_resume("Python SQL"), analyze_vacancy(""))
    assert result["match_score"] == 0
    assert result["warnings"]
