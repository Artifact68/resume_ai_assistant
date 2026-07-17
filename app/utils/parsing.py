from __future__ import annotations

import ast
import csv
from pathlib import Path
from typing import Iterable

from app.utils.text_cleaning import clean_text, compact_list


def parse_list_field(value: object) -> list[str]:
    text = clean_text(value)
    if not text or text == "[]":
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return compact_list([str(item) for item in parsed])
        except (SyntaxError, ValueError):
            inner = text[1:-1]
            return compact_list(part.strip(" '\"") for part in inner.split(","))
    separators = [";", ",", "|"]
    for sep in separators:
        if sep in text:
            return compact_list(part for part in text.split(sep))
    return [text]


def format_salary(row: dict[str, object]) -> str:
    salary_from = clean_text(row.get("salary_from"))
    salary_to = clean_text(row.get("salary_to"))
    currency = clean_text(row.get("salary_currency"))
    empty_amounts = salary_from in {"", "0", "0.0"} and salary_to in {"", "0", "0.0"}
    if empty_amounts or not currency:
        return "не указана"
    if salary_from and salary_to and salary_from not in {"0", "0.0"} and salary_to not in {"0", "0.0"}:
        return f"{salary_from}–{salary_to} {currency}"
    amount = salary_from if salary_from not in {"", "0", "0.0"} else salary_to
    prefix = "от" if salary_from not in {"", "0", "0.0"} else "до"
    return f"{prefix} {amount} {currency}"


def read_csv_rows(path: str | Path, limit: int | None = None) -> Iterable[dict[str, str]]:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV-файл не найден: {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)
        delimiter = ";" if sample.count(";") >= sample.count(",") else ","
        reader = csv.DictReader(handle, delimiter=delimiter)
        for idx, row in enumerate(reader):
            if limit is not None and idx >= limit:
                break
            yield row
