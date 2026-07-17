from __future__ import annotations

from dataclasses import dataclass, field

from app.utils.text_cleaning import clean_text


@dataclass(slots=True)
class TextChunk:
    text: str
    metadata: dict[str, object] = field(default_factory=dict)


def split_text(text: str, chunk_size: int = 1000, overlap: int = 150, min_size: int = 120) -> list[str]:
    normalized = clean_text(text)
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]
    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_size, len(normalized))
        if end < len(normalized):
            boundary = max(normalized.rfind(". ", start, end), normalized.rfind("; ", start, end), normalized.rfind(" ", start, end))
            if boundary > start + min_size:
                end = boundary + 1
        chunk = normalized[start:end].strip()
        if len(chunk) >= min_size:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_document(text: str, metadata: dict[str, object], chunk_size: int = 1000, overlap: int = 150, min_size: int = 120) -> list[TextChunk]:
    chunks = split_text(text, chunk_size=chunk_size, overlap=overlap, min_size=min_size)
    result: list[TextChunk] = []
    for idx, chunk in enumerate(chunks):
        chunk_meta = dict(metadata)
        chunk_meta["chunk_id"] = idx
        result.append(TextChunk(text=chunk, metadata=chunk_meta))
    return result
