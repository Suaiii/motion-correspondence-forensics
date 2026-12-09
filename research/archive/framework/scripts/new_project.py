#!/usr/bin/env python3
"""Create a portable research workspace using only the Python standard library."""

import argparse
from datetime import date
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slug", help="Lowercase letters, numbers and hyphens")
    parser.add_argument("--title", help="Human-readable research question or title")
    parser.add_argument("--output", type=Path, help="Parent directory (default: projects/)")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", args.slug):
        parser.error("slug must contain lowercase letters/numbers separated by single hyphens")

    root = Path(__file__).resolve().parents[1]
    parent = args.output if args.output is not None else root / "projects"
    target = parent / args.slug
    title = args.title or args.slug
    # Read templates before creating the target, so missing templates leave no partial project.
    rendered = {}
    for name in ("BRIEF.md", "STATE.md", "RETROSPECTIVE.md"):
        rendered[name] = (root / "templates" / name).read_text(encoding="utf-8").replace(
            "{{PROJECT}}", title
        ).replace("{{DATE}}", date.today().isoformat())
    parent.mkdir(parents=True, exist_ok=True)
    try:
        target.mkdir()
    except FileExistsError:
        parser.error(f"already exists; no files changed: {target}")
    for name, content in rendered.items():
        (target / name).write_text(content, encoding="utf-8")
    (target / "records").mkdir()
    (target / "records" / "README.md").write_text(
        "# 研究记录\n\n需要追溯重要研究行动时，复制仓库的 templates/RESEARCH_RECORD.md；"
        "重要决策可用 templates/DECISION.md。小任务直接更新 STATE.md 即可。\n",
        encoding="utf-8",
    )
    print(f"Created: {target.resolve()}")
    print("Start with BRIEF.md, then update STATE.md with the recommended next action.")


if __name__ == "__main__":
    main()
