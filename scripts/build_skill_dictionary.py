from __future__ import annotations

import json
from pathlib import Path

from app.services.skill_extractor import HARD_SKILLS, SOFT_SKILLS

out = Path("data/processed/skill_dictionary.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"hard_skills": HARD_SKILLS, "soft_skills": SOFT_SKILLS}, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Saved {out}")
