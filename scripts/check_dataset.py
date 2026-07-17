from __future__ import annotations

import argparse
from collections import Counter

from app.utils.parsing import read_csv_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect vacancies CSV")
    parser.add_argument("csv_path")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    rows = list(read_csv_rows(args.csv_path, limit=args.limit))
    columns = list(rows[0].keys()) if rows else []
    sources = Counter(row.get("data_source", "") for row in rows)
    print({"rows": len(rows), "columns": len(columns), "data_sources": dict(sources)})


if __name__ == "__main__":
    main()
