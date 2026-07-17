from __future__ import annotations

import html
import os
from typing import Any

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")


def esc(value: Any) -> str:
    return html.escape(str(value or ""))


def render_css() -> None:
    st.markdown(
        """
        <style>
            .block-container {padding-top: 2rem; padding-bottom: 3rem;}
            .metric-card {
                border: 1px solid rgba(255,255,255,0.14);
                border-radius: 14px;
                padding: 18px 20px;
                background: rgba(19, 24, 34, 0.95);
                min-height: 130px;
                max-width: 420px;
            }
            .metric-title {font-size: 16px; opacity: 0.8; margin-bottom: 8px;}
            .metric-value {font-size: 34px; font-weight: 800; margin-bottom: 8px;}
            .metric-desc {font-size: 14px; opacity: 0.75; line-height: 1.45;}
            .green-card {
                background: rgba(26, 82, 51, 0.55);
                border-radius: 10px;
                padding: 18px 20px;
                color: #5ef08d;
                line-height: 1.55;
                margin-bottom: 14px;
                min-height: 86px;
            }
            .yellow-card {
                background: rgba(91, 93, 31, 0.55);
                border-radius: 10px;
                padding: 18px 20px;
                color: #f2eea2;
                line-height: 1.55;
                margin-bottom: 14px;
                min-height: 86px;
            }
            .skill-pill {
                background: rgba(28, 73, 113, 0.75);
                border-radius: 10px;
                padding: 16px 18px;
                color: #52adff;
                margin-bottom: 14px;
                font-size: 17px;
            }
            .recommendation-card {
                border: 1px solid rgba(255,255,255,0.16);
                border-radius: 12px;
                padding: 18px 20px;
                margin-bottom: 14px;
                background: rgba(12, 15, 22, 0.92);
                line-height: 1.6;
            }
            .recommendation-card b {font-weight: 800;}
            .about-box {
                border-radius: 10px;
                padding: 20px;
                background: rgba(44, 47, 58, 0.95);
                line-height: 1.6;
                font-size: 17px;
            }
            .small-caption {opacity: 0.72; font-size: 14px; margin-bottom: 8px;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(title: str, value: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">{esc(title)}</div>
            <div class="metric-value">{esc(value)}</div>
            <div class="metric-desc">{esc(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_text_cards(items: list[str], card_class: str, empty_text: str) -> None:
    if not items:
        items = [empty_text]
    for item in items:
        st.markdown(f'<div class="{card_class}">{esc(item)}</div>', unsafe_allow_html=True)


def render_skill_pills(skills: list[str]) -> None:
    if not skills:
        st.markdown('<div class="skill-pill">Недостающие навыки не обнаружены</div>', unsafe_allow_html=True)
        return
    for skill in skills:
        st.markdown(f'<div class="skill-pill">{esc(skill)}</div>', unsafe_allow_html=True)


def render_recommendations(recommendations: dict[str, list[str]]) -> None:
    section_names = {
        "skills": "Навыки",
        "projects": "Проекты",
        "experience": "Опыт",
        "education": "Образование",
        "about": "О себе",
        "summary": "О себе",
        "achievements": "Достижения",
    }

    if not recommendations:
        st.info("Рекомендации не найдены.")
        return

    for section, items in recommendations.items():
        section_title = section_names.get(str(section).lower(), str(section).capitalize())
        for item in items or []:
            problem = item
            recommendation = ""
            if "Рекомендация:" in item:
                problem, recommendation = item.split("Рекомендация:", 1)
            if "Проблема:" in problem:
                problem = problem.split("Проблема:", 1)[-1].strip()

            st.markdown(
                f"""
                <div class="recommendation-card">
                    <p><b>Раздел:</b> {esc(section_title)}</p>
                    <p><b>Проблема:</b> {esc(problem.strip())}</p>
                    {f'<p><b>Рекомендация:</b> {esc(recommendation.strip())}</p>' if recommendation else ''}
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_result(result: dict[str, Any]) -> None:
    match_score = int(result.get("match_score", 0))
    strengths = result.get("strengths", []) or []
    weaknesses = result.get("weaknesses", []) or []
    missing_skills = result.get("missing_skills", []) or []

    st.markdown("## Общая оценка")
    render_metric_card(
        "Match-score",
        f"{match_score}%",
        "Общий показатель соответствия резюме требованиям вакансии.",
    )

    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("## Сильные стороны")
        render_text_cards(strengths, "green-card", "Сильные стороны не выделены.")
    with col2:
        st.markdown("## Слабые места")
        render_text_cards(weaknesses, "yellow-card", "Критичных слабых мест не найдено.")
    with col3:
        st.markdown("## Недостающие навыки")
        render_skill_pills(missing_skills)

    st.markdown("---")
    st.markdown("## Рекомендации по разделам")
    render_recommendations(result.get("recommendations", {}) or {})

    st.markdown("---")
    st.markdown("## Улучшенный блок «О себе»")
    st.markdown('<div class="small-caption">Вариант текста</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="about-box">{esc(result.get("rewritten_about", ""))}</div>', unsafe_allow_html=True)

    st.markdown("## Итоговый вывод")
    st.write(
        f"Резюме соответствует требованиям вакансии примерно на {match_score}%. "
        "Рекомендуется доработать слабые разделы и добавлять недостающие навыки только при наличии реального опыта."
    )

    with st.expander("Использованный RAG-контекст", expanded=False):
        used_context = result.get("used_context", []) or []
        if not used_context:
            st.info("RAG-контекст не найден.")
        for item in used_context:
            title = item.get("title") or "Вакансия"
            score = item.get("score", 0)
            st.markdown(f"**{esc(title)}** · score={score}")
            st.caption(
                f"Источник: {item.get('source', '')} · "
                f"Роль: {item.get('role_name', '')} · "
                f"Регион: {item.get('region_name', '')}"
            )
            st.write(item.get("text", ""))


st.set_page_config(page_title="Resume RAG Advisor", layout="wide")
render_css()

st.title("Resume RAG Advisor")
st.caption("Система рекомендаций для улучшения резюме")

with st.sidebar:
    st.header("Настройки")
    top_k = st.slider("top_k", 1, 20, 5)
    max_new_tokens = st.slider("max_new_tokens", 100, 2000, 700, step=100)
    temperature = st.slider("temperature", 0.0, 1.5, 0.3, step=0.1)

resume_text = st.text_area(
    "Вставьте текст резюме",
    height=260,
    placeholder="Навыки, опыт, проекты, образование...",
)
vacancy_text = st.text_area(
    "Вставьте текст вакансии",
    height=220,
    placeholder="Требования, обязанности, стек...",
)
user_context = st.text_input(
    "Дополнительная цель или комментарий",
    placeholder="Например: хочу устроиться на junior python developer",
)

if st.button("Проанализировать резюме", type="primary"):
    if not resume_text.strip():
        st.error("Введите текст резюме.")
    else:
        with st.spinner("Анализируем резюме и ищем RAG-контекст..."):
            try:
                response = requests.post(
                    f"{API_URL}/analyze",
                    json={
                        "resume_text": resume_text,
                        "vacancy_text": vacancy_text,
                        "user_context": user_context,
                        "top_k": top_k,
                        "max_new_tokens": max_new_tokens,
                        "temperature": temperature,
                    },
                    timeout=120,
                )
                response.raise_for_status()
                result = response.json()
            except requests.RequestException as exc:
                st.error("Не удалось получить рекомендации. Проверьте, запущен ли backend и доступна ли векторная база.")
                st.exception(exc)
            else:
                for warning in result.get("warnings", []):
                    st.warning(warning)
                render_result(result)
