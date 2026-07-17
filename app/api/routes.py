from __future__ import annotations

import logging
import time

from fastapi import APIRouter, HTTPException

from app.api.schemas import AnalyzeRequest, AnalyzeResponse, IndexBuildRequest
from app.core.config import get_settings
from app.rag.document_builder import load_vacancy_chunks
from app.services.match_scorer import calculate_match_score
from app.services.metrics import (
    evaluate_faithfulness,
    llm_judge_3tuple,
    ragas_answer_relevancy,
    ragas_context_precision,
    recall_at_k,
)
from app.services.resume_analyzer import analyze_resume
from app.services.vacancy_analyzer import analyze_vacancy

router = APIRouter()
logger = logging.getLogger(__name__)


def get_app_state():
    from app.api.main import app_state

    return app_state


def _generated_answer_text(generated: dict[str, object]) -> str:
    recommendation_items = [
        str(item)
        for values in (generated.get("recommendations") or {}).values()
        for item in (values or [])
    ]
    parts = [
        str(generated.get("summary") or ""),
        *[str(item) for item in (generated.get("strengths") or [])],
        *[str(item) for item in (generated.get("weaknesses") or [])],
        *recommendation_items,
        str(generated.get("rewritten_about") or ""),
    ]
    return "\n".join(part.strip() for part in parts if part.strip())


@router.get("/health")
def health() -> dict[str, object]:
    state = get_app_state()
    settings = get_settings()
    qdrant_available = state["store"].available
    return {
        "status": "ok" if qdrant_available or state["store"].collection_exists() else "degraded",
        "model_loaded": state["generator"].loaded,
        "retriever_available": state["retriever"].available,
        "qdrant_available": qdrant_available,
        "collection_name": settings.collection_name,
    }


@router.post("/analyze", response_model=AnalyzeResponse)
def analyze(request: AnalyzeRequest) -> dict[str, object]:
    started = time.perf_counter()
    state = get_app_state()
    model_pipeline = state["generator"].pipeline

    resume = analyze_resume(request.resume_text, model_pipeline=model_pipeline)
    vacancy = analyze_vacancy(request.vacancy_text, model_pipeline=model_pipeline)
    score = calculate_match_score(
        resume_analysis=resume,
        vacancy_analysis=vacancy,
        embedding_model=state["embeddings"],
    )
    query = "\n".join(
        part
        for part in [
            request.user_context,
            request.vacancy_text,
            request.resume_text[:2000],
            " ".join(resume.get("hard_skills", []) or []),
            " ".join(vacancy.get("hard_skills", []) or []),
        ]
        if part
    )
    context = state["retriever"].search(query, top_k=request.top_k)

    warnings = [
        *list(resume.get("warnings", []) or []),
        *list(vacancy.get("warnings", []) or []),
        *list(score.get("warnings", []) or []),
    ]
    if not context:
        warnings.append("RAG-контекст не найден: проверьте, построен ли индекс вакансий, или уменьшите ограничения поиска.")

    generated = state["generator"].generate(
        resume_text=request.resume_text,
        vacancy_text=request.vacancy_text,
        user_context=request.user_context,
        score=score,
        retrieved_context=context,
        max_new_tokens=request.max_new_tokens,
        temperature=request.temperature,
    )

    answer_text = _generated_answer_text(generated)
    faithfulness = evaluate_faithfulness(
        answer=answer_text,
        contexts=context,
        judge_pipeline=model_pipeline,
    )
    recall = recall_at_k(request.relevant_ids, context)
    answer_relevancy = ragas_answer_relevancy(
        query=query,
        answer=answer_text,
        judge_pipeline=model_pipeline,
        n_questions=3,
    )
    context_precision = ragas_context_precision(
        query=query,
        contexts=context,
        judge_pipeline=model_pipeline,
    )
    judge = llm_judge_3tuple(
        query=query,
        answer=answer_text,
        contexts=context,
        judge_pipeline=model_pipeline,
    )

    if recall["evaluated"]:
        logger.info(
            "rag_metrics recall_at_k=%.4f found=%d relevant=%d retrieved=%d k=%d faithfulness=%.4f supported_claims=%d claims=%d",
            float(recall["recall"]),
            int(recall["found_count"]),
            int(recall["relevant_count"]),
            int(recall["retrieved_count"]),
            request.top_k,
            float(faithfulness["faithfulness"]),
            int(faithfulness["supported_count"]),
            int(faithfulness["claims_count"]),
        )
    else:
        logger.info(
            "rag_metrics recall_at_k=not_evaluated reason=no_relevant_ids k=%d retrieved=%d faithfulness=%.4f supported_claims=%d claims=%d",
            request.top_k,
            int(recall["retrieved_count"]),
            float(faithfulness["faithfulness"]),
            int(faithfulness["supported_count"]),
            int(faithfulness["claims_count"]),
        )

    logger.info(
        "ragas_metrics answer_relevancy=%.4f context_precision=%.4f top_k=%d contexts=%d elapsed_ms=%.2f",
        answer_relevancy,
        context_precision,
        request.top_k,
        len(context),
        (time.perf_counter() - started) * 1000,
    )
    logger.info(
        "llm_judge score=%d source=%s reason=%s",
        int(judge["score"]),
        str(judge["source"]),
        str(judge["reason"]),
    )

    return {
        "match_score": score["match_score"],
        "summary": generated["summary"],
        "strengths": generated["strengths"],
        "weaknesses": generated["weaknesses"],
        "matched_skills": score["matched_skills"],
        "missing_skills": score["missing_skills"],
        "recommendations": generated["recommendations"],
        "rewritten_about": generated["rewritten_about"],
        "used_context": context,
        "warnings": warnings,
    }


@router.post("/index/build")
def build_index(request: IndexBuildRequest) -> dict[str, object]:
    state = get_app_state()
    try:
        chunks = load_vacancy_chunks(request.csv_path, limit=request.limit)
        indexed = state["retriever"].index(chunks, recreate=request.recreate, batch_size=get_settings().indexing_batch_size)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"collection_name": request.collection_name, "indexed_chunks": indexed, "status": "ok"}


@router.get("/index/status")
def index_status() -> dict[str, object]:
    state = get_app_state()
    settings = get_settings()
    return {**state["store"].status(), "embedding_model": settings.embedding_model_name}
