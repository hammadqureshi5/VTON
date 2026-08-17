"""Discover prompt categories and prompts from the local `prompts/` tree.

Layout (recommended):
    flux app/
      prompts/
        upper-garment/
          prompt_01.txt
          prompt_02.txt
        lower-garment/
          prompt_01.txt

Each category is a directory. Each prompt is a .txt file inside it. The
category is the directory name; the prompt label is the filename without
extension.
"""
from __future__ import annotations

from pathlib import Path
from typing import TypedDict


PROMPTS_ROOT = Path(__file__).parent / "prompts"


class PromptEntry(TypedDict):
    label: str   # filename without .txt
    text: str    # full file contents


class Category(TypedDict):
    name: str
    prompts: list[PromptEntry]


def discover() -> list[Category]:
    """Walk `prompts/` and return categories → prompts.

    Returns an empty list if the directory doesn't exist yet (the UI will
    show a clear "no categories found" message and the user can create one).
    """
    if not PROMPTS_ROOT.is_dir():
        return []

    out: list[Category] = []
    for cat_dir in sorted(p for p in PROMPTS_ROOT.iterdir() if p.is_dir()):
        prompts: list[PromptEntry] = []
        for txt in sorted(cat_dir.glob("*.txt")):
            prompts.append({"label": txt.stem, "text": txt.read_text(encoding="utf-8")})
        if prompts:
            out.append({"name": cat_dir.name, "prompts": prompts})
    return out


def get_prompt(category: str, label: str) -> str | None:
    """Return the text of one prompt, or None if not found."""
    path = PROMPTS_ROOT / category / f"{label}.txt"
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


def get_first_prompt(category: str) -> str | None:
    """Return the text of the first prompt found in the category."""
    cat_dir = PROMPTS_ROOT / category
    if not cat_dir.is_dir():
        return None
    for txt in sorted(cat_dir.glob("*.txt")):
        return txt.read_text(encoding="utf-8")
    return None
