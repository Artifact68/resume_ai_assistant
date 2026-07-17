from pathlib import Path


def test_rag_quality_metrics_are_not_rendered_in_frontend():
    source = Path("frontend/streamlit_app.py").read_text(encoding="utf-8")

    assert "Recall@" not in source
    assert "Faithfulness" not in source
    assert "calculate_recall_at_k" not in source
    assert "calculate_faithfulness" not in source
