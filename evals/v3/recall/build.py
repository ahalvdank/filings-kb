"""Helpers for the v3 recall question set: disjointness from v2 and the freeze check.

The pool/sheet ``main()`` is added once the owner has picked and frozen ``questions.yaml``.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

# A v3 question is a near-duplicate of a v2 one when word-token Jaccard reaches this.
PARAPHRASE_JACCARD = 0.5

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def check_disjoint(v3: list[dict], v2: list[dict]) -> list[str]:
    """Return one violation message per v3 question that repeats a v2 question.

    A violation is an id collision, or word-token Jaccard >= 0.5 between the
    lowercased question texts (so a light paraphrase counts as a repeat).
    """
    v2_tokens = [(q["id"], q["question"], _tokens(q["question"])) for q in v2]
    v2_ids = {q["id"] for q in v2}
    violations: list[str] = []
    for q in v3:
        if q["id"] in v2_ids:
            violations.append(f"{q['id']}: id collides with a v2 question id")
        toks = _tokens(q["question"])
        for v2_id, v2_text, v2_toks in v2_tokens:
            score = _jaccard(toks, v2_toks)
            if score >= PARAPHRASE_JACCARD:
                violations.append(
                    f"{q['id']}: Jaccard {score:.2f} with v2 {v2_id} ({v2_text!r})"
                )
    return violations


def _git(path: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=path.parent, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {path.parent}: {result.stderr.strip()}")
    return result.stdout.strip()


def assert_frozen(path: Path) -> str:
    """Return the commit SHA that last changed ``path``.

    Raises RuntimeError if the file has uncommitted changes (modified, staged or
    untracked) or has never been committed, so a pool is only built from a
    question set that is pinned to a commit.
    """
    path = Path(path)
    if _git(path, "status", "--porcelain", "--", path.name):
        raise RuntimeError(f"{path} has uncommitted changes or is untracked; commit it before building")
    sha = _git(path, "log", "-1", "--format=%H", "--", path.name)
    if not sha:
        raise RuntimeError(f"{path} has no commit history; commit it before building")
    return sha
