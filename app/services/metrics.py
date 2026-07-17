from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Sequence
from typing import Any

_TOKEN_RE = re.compile(r"[\wа-яА-ЯёЁ+#]+(?:[.-][\wа-яА-ЯёЁ+#]+)*", re.UNICODE)


def _tokens(text: str) -> set[str]:
    return {token.casefold() for token in _TOKEN_RE.findall(text) if len(token) >= 2}


def _cosine_token_similarity(a: str, b: str) -> float:
    a_tokens = _tokens(a)
    b_tokens = _tokens(b)
    if not a_tokens or not b_tokens:
        return 0.0
    intersection = len(a_tokens & b_tokens)
    return intersection / math.sqrt(len(a_tokens) * len(b_tokens))


def _parse_last_json_object(text: str) -> dict[str, Any] | None:
    """Return the last valid JSON object from a model response."""
    decoder = json.JSONDecoder()
    parsed: dict[str, Any] | None = None
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            parsed = value
    return parsed


def _judge_completion(judge_pipeline: object, prompt: str, *, max_new_tokens: int) -> str:
    output = judge_pipeline(
        prompt,
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        do_sample=False,
    )
    if isinstance(output, list) and output:
        output = output[0]
    if isinstance(output, dict):
        output = output.get("generated_text", "")
    text = str(output or "")
    if text.startswith(prompt):
        text = text[len(prompt) :]
    return text.strip()


def _context_text(contexts: Iterable[dict[str, object]]) -> str:
    parts = [str(item.get("text") or "").strip() for item in contexts]
    return "\n\n".join(part for part in parts if part)


def extract_claims_with_judge(answer: str, judge_pipeline: object) -> list[str]:
    """Split a generated answer into atomic factual claims with Qwen2.5-Instruct."""
    prompt = (
        "Раздели ответ на отдельные фактические утверждения.\n"
        "Каждое утверждение должно содержать только один проверяемый факт.\n"
        "Не добавляй новые сведения.\n"
        "Верни только JSON без Markdown.\n\n"
        "Формат ответа:\n"
        '{"claims": ["утверждение 1", "утверждение 2"]}\n\n'
        f"Ответ:\n{answer}"
    )
    completion = _judge_completion(judge_pipeline, prompt, max_new_tokens=512)
    payload = _parse_last_json_object(completion) or {}
    raw_claims = payload.get("claims", [])
    if not isinstance(raw_claims, list):
        raise ValueError("Judge returned an invalid claims payload")

    claims: list[str] = []
    for item in raw_claims:
        claim = str(item).strip()
        if claim and claim not in claims:
            claims.append(claim)
    return claims[:50]


def check_claim_with_judge(context: str, claim: str, judge_pipeline: object) -> dict[str, object]:
    """Classify one claim as supported (1) or unsupported (0) by the RAG context."""
    prompt = (
        "Ты являешься моделью-судьёй для оценки RAG-системы.\n\n"
        "Определи, подтверждается ли утверждение предоставленным контекстом.\n\n"
        "Правила:\n"
        "1. Используй только информацию из контекста.\n"
        "2. Не используй собственные знания.\n"
        "3. Если в контексте нет достаточного подтверждения, установи supported=0.\n"
        "4. Если утверждение прямо указано в контексте или однозначно из него следует, установи supported=1.\n"
        "5. Верни только JSON без Markdown.\n\n"
        f"Контекст:\n{context}\n\n"
        f"Утверждение:\n{claim}\n\n"
        "Формат ответа:\n"
        '{"supported": 0, "explanation": "краткое объяснение"}'
    )
    completion = _judge_completion(judge_pipeline, prompt, max_new_tokens=160)
    payload = _parse_last_json_object(completion) or {}
    raw_supported = payload.get("supported", 0)
    try:
        supported = 1 if int(raw_supported) == 1 else 0
    except (TypeError, ValueError):
        supported = 0
    return {
        "claim": claim,
        "supported": supported,
        "explanation": str(payload.get("explanation", "")).strip(),
    }


def evaluate_faithfulness(
    answer: str,
    contexts: Iterable[dict[str, object]],
    judge_pipeline: object | None,
) -> dict[str, object]:
    """Evaluate Faithfulness with a two-stage Qwen2.5-Instruct judge."""
    answer = str(answer or "").strip()
    context = _context_text(contexts)
    if not answer:
        return {
            "faithfulness": 0.0,
            "supported_count": 0,
            "claims_count": 0,
            "claims": [],
            "results": [],
            "source": "empty_answer",
        }
    if not context:
        return {
            "faithfulness": 0.0,
            "supported_count": 0,
            "claims_count": 0,
            "claims": [],
            "results": [],
            "source": "empty_context",
        }
    if judge_pipeline is None:
        return {
            "faithfulness": 0.0,
            "supported_count": 0,
            "claims_count": 0,
            "claims": [],
            "results": [],
            "source": "judge_unavailable",
            "error": "Qwen2.5-Instruct judge pipeline is not loaded",
        }

    try:
        claims = extract_claims_with_judge(answer, judge_pipeline)
    except Exception as exc:
        return {
            "faithfulness": 0.0,
            "supported_count": 0,
            "claims_count": 0,
            "claims": [],
            "results": [],
            "source": "judge_error",
            "error": f"Claim extraction failed: {exc}",
        }

    if not claims:
        return {
            "faithfulness": 0.0,
            "supported_count": 0,
            "claims_count": 0,
            "claims": [],
            "results": [],
            "source": "qwen_judge",
        }

    results: list[dict[str, object]] = []
    for claim in claims:
        try:
            results.append(check_claim_with_judge(context, claim, judge_pipeline))
        except Exception as exc:
            results.append({"claim": claim, "supported": 0, "explanation": f"Judge error: {exc}"})

    supported_count = sum(int(item["supported"]) for item in results)
    faithfulness = supported_count / len(claims)
    return {
        "faithfulness": max(0.0, min(1.0, faithfulness)),
        "supported_count": supported_count,
        "claims_count": len(claims),
        "claims": claims,
        "results": results,
        "source": "qwen_judge",
    }


def ragas_faithfulness(
    answer: str,
    contexts: Iterable[dict[str, object]],
    judge_pipeline: object | None = None,
) -> float:
    """Compatibility wrapper returning Faithfulness in the [0, 1] range."""
    result = evaluate_faithfulness(answer, contexts, judge_pipeline)
    return float(result["faithfulness"])


def _normalize_document_id(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def recall_at_k(
    relevant_ids: Sequence[object],
    contexts: Iterable[dict[str, object]],
) -> dict[str, object]:
    """Calculate Recall@k by intersecting ground-truth and retrieved chunk IDs.

    Recall@k = |Relevant ∩ Retrieved@k| / |Relevant|.
    The caller is responsible for passing only the first k retrieved contexts.
    """
    relevant = {
        normalized
        for item in relevant_ids
        if (normalized := _normalize_document_id(item))
    }
    retrieved = {
        normalized
        for item in contexts
        if (normalized := _normalize_document_id(item.get("chunk_id") or item.get("id")))
    }

    if not relevant:
        return {
            "recall": 0.0,
            "evaluated": False,
            "found_count": 0,
            "relevant_count": 0,
            "retrieved_count": len(retrieved),
            "found_ids": [],
            "missing_ids": [],
        }

    found = relevant & retrieved
    missing = relevant - retrieved
    value = len(found) / len(relevant)
    return {
        "recall": max(0.0, min(1.0, value)),
        "evaluated": True,
        "found_count": len(found),
        "relevant_count": len(relevant),
        "retrieved_count": len(retrieved),
        "found_ids": sorted(found),
        "missing_ids": sorted(missing),
    }


def mean_recall_at_k(test_queries: Sequence[dict[str, object]], retriever: object, k: int) -> float:
    """Calculate mean Recall@k for a labelled evaluation dataset."""
    recall_values: list[float] = []
    for item in test_queries:
        query = str(item.get("text") or item.get("query") or "").strip()
        relevant_ids = item.get("relevant_ids") or []
        if not query or not isinstance(relevant_ids, Sequence) or isinstance(relevant_ids, (str, bytes)):
            continue

        contexts = retriever.search(query, top_k=k)
        result = recall_at_k(relevant_ids, contexts)
        if result["evaluated"]:
            recall_values.append(float(result["recall"]))

    return sum(recall_values) / len(recall_values) if recall_values else 0.0


def ragas_answer_relevancy(
    query: str,
    answer: str,
    judge_pipeline: object | None = None,
    n_questions: int = 3,
) -> float:
    """Answer relevancy via reverse questions generated from the answer."""
    generated_questions: list[str] = []
    if judge_pipeline is not None:
        prompt = (
            "Сгенерируй N кратких вопросов, на которые данный answer был бы корректным ответом.\n"
            "Верни только JSON: {\"questions\": [\"...\"]}.\n"
            f"N={n_questions}.\n\nanswer:\n{answer}"
        )
        try:
            completion = _judge_completion(judge_pipeline, prompt, max_new_tokens=220)
            payload = _parse_last_json_object(completion) or {}
            questions = payload.get("questions", [])
            if isinstance(questions, list):
                generated_questions = [str(item).strip() for item in questions if str(item).strip()][:n_questions]
        except Exception:
            generated_questions = []

    if not generated_questions:
        generated_questions = [part.strip() for part in re.split(r"[.!?;\n]+", answer) if part.strip()][:n_questions]
    if not generated_questions:
        return 0.0

    similarities = [_cosine_token_similarity(query, question) for question in generated_questions]
    return sum(similarities) / len(similarities)


def ragas_context_precision(
    query: str,
    contexts: Iterable[dict[str, object]],
    judge_pipeline: object | None = None,
) -> float:
    """Context precision: weighted relevance by rank position."""
    ranked = list(contexts)
    if not ranked:
        return 0.0

    weighted_sum = 0.0
    normalizer = 0.0
    for index, item in enumerate(ranked, start=1):
        text = str(item.get("text") or "")
        relevance = 0.0
        if judge_pipeline is not None:
            prompt = (
                "Оцени релевантность контекста запросу по шкале 0..1. "
                "Верни только JSON: {\"relevance\": float}.\n\n"
                f"query:\n{query}\n\ncontext:\n{text[:900]}"
            )
            try:
                completion = _judge_completion(judge_pipeline, prompt, max_new_tokens=80)
                payload = _parse_last_json_object(completion) or {}
                relevance = max(0.0, min(1.0, float(payload.get("relevance", 0.0))))
            except Exception:
                relevance = 0.0
        if relevance == 0.0:
            relevance = _cosine_token_similarity(query, text)
        weight = 1.0 / math.log2(index + 1)
        weighted_sum += relevance * weight
        normalizer += weight
    return weighted_sum / normalizer if normalizer else 0.0


def llm_judge_3tuple(
    query: str,
    answer: str,
    contexts: Iterable[dict[str, object]],
    judge_pipeline: object | None = None,
) -> dict[str, object]:
    """LLM-Judge on the canonical (query, answer, context) tuple."""
    context = _context_text(contexts)
    if judge_pipeline is not None:
        prompt = (
            "Ты LLM-судья качества RAG ответа.\n"
            "Оцени ответ по шкале 1-5 на основе трёх входов: query, answer, context.\n"
            "Критерии: релевантность query, верность контексту и полезность.\n"
            "Верни только JSON: {\"score\": int, \"reason\": str}.\n\n"
            f"query:\n{query}\n\nanswer:\n{answer}\n\ncontext:\n{context}"
        )
        try:
            completion = _judge_completion(judge_pipeline, prompt, max_new_tokens=180)
            payload = _parse_last_json_object(completion) or {}
            score = min(5, max(1, int(payload.get("score", 3))))
            return {"score": score, "reason": str(payload.get("reason", "")), "source": "llm"}
        except Exception:
            pass

    relevancy = ragas_answer_relevancy(query, answer)
    score = min(5, max(1, round(1 + 4 * relevancy)))
    return {
        "score": score,
        "reason": f"fallback_judge answer_relevancy={relevancy:.4f}",
        "source": "fallback",
    }
