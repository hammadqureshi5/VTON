"""Check that every combination in vton_supported_combinations.csv has a prompt.

Run: python verify_prompts.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import prompts as prompts_mod


CSV_PATH = Path(__file__).parent / "vton_supported_combinations.csv"

# CSV vton_type -> prompts/ directory name
CATEGORY_DIRS = {
    "full_body": "full-body",
    "upper_body": "upper-body",
    "lower_body": "lower-body",
}


def main() -> int:
    with CSV_PATH.open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("vton_type")]

    expected: set[tuple[str, str]] = set()
    missing: list[str] = []

    for row in rows:
        category = CATEGORY_DIRS[row["vton_type"]]
        label = f"{row['person_outfit']}__to__{row['garment_type']}"
        expected.add((category, label))
        if prompts_mod.get_prompt(category, label) is None:
            missing.append(f"{category}/{label}.txt")

    found = {
        (cat["name"], p["label"])
        for cat in prompts_mod.discover()
        for p in cat["prompts"]
        if not p["label"].startswith("_")
    }
    extra = sorted(f"{c}/{l}.txt" for c, l in found - expected)

    print(f"combinations in CSV: {len(expected)}")
    print(f"scenario prompts on disk: {len(found)}")
    for cat in prompts_mod.discover():
        print(f"  {cat['name']}: {len(cat['prompts'])} prompts (incl. generic)")

    if missing:
        print("\nMISSING:")
        for m in missing:
            print(f"  {m}")
    if extra:
        print("\nEXTRA (not in CSV):")
        for e in extra:
            print(f"  {e}")

    if not missing and not extra:
        print("\nOK — every combination has exactly one prompt.")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
