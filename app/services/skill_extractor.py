from __future__ import annotations

import html
import re
from dataclasses import dataclass, field

from app.utils.text_cleaning import clean_text, compact_list


@dataclass(slots=True)
class SkillProfile:
    hard_skills: list[str] = field(default_factory=list)
    soft_skills: list[str] = field(default_factory=list)
    target_role: str = ""
    weak_phrases: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


_SECTION_ALIASES: dict[str, set[str]] = {
    "vacancy_hard": {
        "требования",
    },
    "resume_hard": {
        "навыки",
    },
    "soft": {
        "soft skills",
        "soft skill",
    },
    "stop": {
        "обязанности",
        "задачи",
        "условия",
        "описание",
        "описание вакансии",
        "о компании",
        "что предлагаем",
        "мы предлагаем",
        "будет плюсом",
        "желательно",
        "опыт",
        "опыт работы",
        "проекты",
        "образование",
        "о себе",
        "достижения",
        "дополнительно",
        "контакты",
    },
}

_CATEGORY_PREFIXES = {
    "языки",
    "языки программирования",
    "фреймворки",
    "библиотеки",
    "базы данных",
    "инструменты",
    "технологии",
    "методологии",
    "платформы",
    "прочее",
}

_MARKDOWN_PREFIX_RE = re.compile(r"^\s{0,3}#{1,6}\s*")
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*+•–—]+|\d+[.)])\s*")
_WHITESPACE_RE = re.compile(r"\s+")
_SEPARATOR_RE = re.compile(r"\s*(?:;|,|\|)\s*")


def _preserve_lines(value: object) -> str:
    """Normalize text without destroying section boundaries."""
    if value is None:
        return ""
    raw = html.unescape(str(value)).replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.replace("\t", " ").rstrip() for line in raw.split("\n")]
    return "\n".join(lines).strip()


def _normalize_heading(value: str) -> str:
    value = html.unescape(value)
    value = _MARKDOWN_PREFIX_RE.sub("", value)
    value = _LIST_PREFIX_RE.sub("", value)
    value = value.replace("**", "").replace("__", "").replace("`", "")
    value = value.strip().rstrip(":").strip()
    return _WHITESPACE_RE.sub(" ", value).casefold()


def _heading_kind(label: str, document_type: str) -> str | None:
    normalized = _normalize_heading(label)
    hard_key = "vacancy_hard" if document_type == "vacancy" else "resume_hard"
    if normalized in _SECTION_ALIASES[hard_key]:
        return "hard"
    if normalized in _SECTION_ALIASES["soft"]:
        return "soft"
    if normalized in _SECTION_ALIASES["stop"]:
        return "stop"
    return None


def _split_heading_line(line: str, document_type: str) -> tuple[str | None, str]:
    """Return section kind and optional content written after the heading."""
    prepared = _MARKDOWN_PREFIX_RE.sub("", line.strip())
    prepared = _LIST_PREFIX_RE.sub("", prepared)
    prepared = prepared.replace("**", "").replace("__", "").replace("`", "").strip()

    if ":" in prepared:
        label, remainder = prepared.split(":", 1)
        kind = _heading_kind(label, document_type)
        if kind is not None:
            return kind, remainder.strip()

    kind = _heading_kind(prepared, document_type)
    if kind is not None:
        return kind, ""
    return None, ""


def _strip_category_prefix(line: str) -> str:
    if ":" not in line:
        return line
    prefix, remainder = line.split(":", 1)
    if _normalize_heading(prefix) in _CATEGORY_PREFIXES:
        return remainder.strip()
    return line


def _clean_skill_item(value: str) -> str:
    value = _LIST_PREFIX_RE.sub("", value.strip())
    value = value.strip().strip("[]{}()")
    value = value.rstrip(".;,").strip()
    value = _WHITESPACE_RE.sub(" ", value)
    return clean_text(value)


def _parse_skill_lines(lines: list[str]) -> list[str]:
    skills: list[str] = []
    for raw_line in lines:
        line = _LIST_PREFIX_RE.sub("", raw_line.strip())
        line = _strip_category_prefix(line)
        if not line:
            continue

        parts = _SEPARATOR_RE.split(line)
        for part in parts:
            skill = _clean_skill_item(part)
            if skill:
                skills.append(skill)
    return compact_list(skills)


def extract_sections(text: str, *, document_type: str) -> tuple[list[str], list[str], dict[str, bool]]:
    """Extract raw hard/soft section lines from a formatted document."""
    if document_type not in {"resume", "vacancy"}:
        raise ValueError("document_type must be 'resume' or 'vacancy'")

    source = _preserve_lines(text)
    hard_lines: list[str] = []
    soft_lines: list[str] = []
    active_section: str | None = None
    found = {"hard": False, "soft": False}

    for raw_line in source.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        kind, inline_content = _split_heading_line(line, document_type)
        if kind is not None:
            if kind == "stop":
                active_section = None
                continue

            active_section = kind
            found[kind] = True
            if inline_content:
                if kind == "hard":
                    hard_lines.append(inline_content)
                else:
                    soft_lines.append(inline_content)
            continue

        if active_section == "hard":
            hard_lines.append(line)
        elif active_section == "soft":
            soft_lines.append(line)

    return hard_lines, soft_lines, found


def _format_warning(document_type: str, section: str, *, empty: bool) -> str:
    if document_type == "vacancy":
        title = "Требования:" if section == "hard" else "Soft skills:"
        document_name = "вакансии"
    else:
        title = "Навыки:" if section == "hard" else "Soft skills:"
        document_name = "резюме"

    if empty:
        return f"Раздел «{title}» в тексте {document_name} найден, но не содержит навыков."
    return f"В тексте {document_name} не найден обязательный раздел «{title}»."


def extract_skills(
    text: str,
    model_pipeline: object | None = None,
    *,
    document_type: str,
) -> SkillProfile:
    """Extract skills only from explicitly marked sections.

    Vacancy format:
      Требования:  -> hard skills
      Soft skills: -> soft skills

    Resume format:
      Навыки:      -> hard skills
      Soft skills: -> soft skills

    The model_pipeline argument is retained for API compatibility but is not used.
    """
    del model_pipeline

    source = _preserve_lines(text)
    if not source:
        return SkillProfile(warnings=["Skill extraction skipped: empty input text"])

    hard_lines, soft_lines, found = extract_sections(source, document_type=document_type)
    hard_skills = _parse_skill_lines(hard_lines)
    soft_skills = _parse_skill_lines(soft_lines)

    warnings: list[str] = []
    for section, skills in (("hard", hard_skills), ("soft", soft_skills)):
        if not found[section]:
            warnings.append(_format_warning(document_type, section, empty=False))
        elif not skills:
            warnings.append(_format_warning(document_type, section, empty=True))

    return SkillProfile(
        hard_skills=hard_skills,
        soft_skills=soft_skills,
        warnings=warnings,
    )
