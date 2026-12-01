"""Chunk-start structure counts: how many chunks begin mid-list or mid-table.

Heuristics are fixed by spec section 2.4; do not tune them to hit a target count.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from contextlib import closing
from pathlib import Path
from typing import Literal

from evals.v2.recall.pool import _connect_ro

Kind = Literal["bullet", "table_row", "lowercase", "prose"]
KINDS: tuple[Kind, ...] = ("bullet", "table_row", "lowercase", "prose")

_BULLET_CHARS = "•·●▪-–"
_TABLE_ROW = re.compile(r"(\$?\(?[\d,]+\)?[\s\xa0—]+){2,}")


def chunk_start_kind(text: str) -> Kind:
    """Classify how a chunk begins: bullet, table_row, lowercase or prose."""
    stripped = text.lstrip()
    if stripped and stripped[0] in _BULLET_CHARS:
        return "bullet"
    # Match the raw line: trailing NBSP is part of the row pattern.
    first_line = text.split("\n", 1)[0]
    if _TABLE_ROW.search(first_line) and not first_line.rstrip().endswith((".", ":")):
        return "table_row"
    if stripped and stripped[0].islower():
        return "lowercase"
    return "prose"


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def structure_report(db: Path) -> dict:
    """Count chunk-start kinds over every row of ``chunks`` (read-only).

    Returns n_chunks, counts, share (4 dp) and meta (git_commit, db_counts).
    """
    counts = dict.fromkeys(KINDS, 0)
    with closing(_connect_ro(Path(db))) as conn:
        for (text,) in conn.execute("SELECT text FROM chunks"):
            counts[chunk_start_kind(text or "")] += 1
        tables = [
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        db_counts = {
            t: conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in tables
        }
    n = sum(counts.values())
    share = {k: round(v / n, 4) if n else 0.0 for k, v in counts.items()}
    return {
        "n_chunks": n,
        "counts": counts,
        "share": share,
        "meta": {"git_commit": _git_commit(), "db_counts": db_counts},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = structure_report(args.db)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("n_chunks", "counts", "share")}))


if __name__ == "__main__":
    main()
