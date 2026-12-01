"""Phase C dev/test split, by company, so no company appears on both sides.

Dev and test sections are drawn from disjoint company sets. Sections already used in the v2
claim audit are excluded from both sides. The test sections must jointly cover all claim types.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
from contextlib import closing
from pathlib import Path

from evals.v2.claim_audit.build import _evidence_claims
from evals.v2.recall.pool import _connect_ro
from filings_kb.store import CLAIM_TYPES

REPO = Path(__file__).resolve().parents[3]
V2_SAMPLE = REPO / "evals" / "v2" / "claim_audit" / "sample.json"
N_SECTIONS = 12
MAX_SEED_ATTEMPTS = 10
_ALIASES = {"GOOG": "GOOGL"}


def _normalise(ticker: str) -> str:
    t = ticker.strip().upper()
    return _ALIASES.get(t, t)


def split_companies(
    tickers: list[str], seed: int, test_share: float = 0.5
) -> tuple[list[str], list[str]]:
    """Split tickers into disjoint (dev, test) lists, each sorted.

    Tickers are normalised (upper case, ``GOOG`` -> ``GOOGL``) and deduplicated first, so an
    alias can never land on both sides. The result does not depend on input order.
    """
    unique = sorted({_normalise(t) for t in tickers})
    rng = random.Random(seed)
    rng.shuffle(unique)
    n_test = round(len(unique) * test_share)
    return sorted(unique[n_test:]), sorted(unique[:n_test])


def v2_audit_sections(sample: Path = V2_SAMPLE) -> set[tuple[str, str]]:
    """``(accession, item)`` of every claim in the v2 audit sample."""
    claims = json.loads(Path(sample).read_text())["claims"]
    return {(c["accession"], c["item"]) for c in claims}


def pick_sections(
    db: Path,
    tickers: list[str],
    n: int,
    seed: int,
    exclude_accession_items: set[tuple[str, str]],
) -> list[dict]:
    """Choose ``n`` sections of ``tickers``: greedy cover of all claim types, then random fill.

    Returns dicts with ticker, fiscal_year, accession, item and claim_types (sorted).

    Raises:
        ValueError: if the eligible sections cannot cover every claim type.
    """
    wanted = {_normalise(t) for t in tickers}
    with closing(_connect_ro(Path(db))) as conn:
        claims = _evidence_claims(conn)
    sections: dict[tuple[str, str], dict] = {}
    for c in claims:
        key = (c["accession"], c["item"])
        ticker = _normalise(c["ticker"])
        if ticker not in wanted or key in exclude_accession_items:
            continue
        sec = sections.setdefault(key, {
            "ticker": ticker, "fiscal_year": c["fiscal_year"],
            "accession": c["accession"], "item": c["item"], "types": set()})
        sec["types"].add(c["claim_type"])
    missing = set(CLAIM_TYPES) - set().union(*(s["types"] for s in sections.values()), set())
    if missing:
        raise ValueError(f"cannot cover types: {sorted(missing)}")

    rng = random.Random(seed)
    remaining = [sections[k] for k in sorted(sections)]
    chosen: list[dict] = []
    uncovered = set(CLAIM_TYPES)
    while uncovered:
        gain = max(len(s["types"] & uncovered) for s in remaining)
        best = rng.choice([s for s in remaining if len(s["types"] & uncovered) == gain])
        chosen.append(best)
        remaining.remove(best)
        uncovered -= best["types"]
    if len(chosen) > n:
        raise ValueError(f"cannot cover types: needs {len(chosen)} sections, n={n}")
    chosen += rng.sample(remaining, min(n - len(chosen), len(remaining)))
    return [
        {"ticker": s["ticker"], "fiscal_year": s["fiscal_year"], "accession": s["accession"],
         "item": s["item"], "claim_types": sorted(s["types"])}
        for s in sorted(chosen, key=lambda s: (s["ticker"], s["accession"], s["item"]))
    ]


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout


def _meta(db: Path) -> dict:
    with closing(_connect_ro(Path(db))) as conn:
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name")]
        db_counts = {t: conn.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in tables}
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {"git_commit": commit.strip() if commit else None,
            "dirty": None if status is None else bool(status.strip()),
            "db_counts": db_counts}


def build_split(db: Path, seed: int, n: int = N_SECTIONS) -> dict:
    """Split the companies of ``db`` and pick sections, trying seeds ``seed``..``seed+9``.

    A seed is rejected when either side cannot cover all claim types. ``seed`` in the result
    is the one used; ``meta.seed_requested`` is the first one tried.
    """
    with closing(_connect_ro(Path(db))) as conn:
        tickers = sorted({_normalise(c["ticker"]) for c in _evidence_claims(conn)})
    excluded = v2_audit_sections()
    last_error: ValueError | None = None
    for attempt in range(MAX_SEED_ATTEMPTS):
        used = seed + attempt
        dev, test = split_companies(tickers, used)
        try:
            dev_sections = pick_sections(db, dev, n, used, excluded)
            test_sections = pick_sections(db, test, n, used, excluded)
        except ValueError as exc:
            last_error = exc
            continue
        meta = _meta(db)
        meta["seed_requested"] = seed
        return {"seed": used, "dev_tickers": dev, "test_tickers": test,
                "dev_sections": dev_sections, "test_sections": test_sections,
                "excluded_v2": [list(k) for k in sorted(excluded)], "meta": meta}
    raise ValueError(f"no seed in {seed}..{seed + MAX_SEED_ATTEMPTS - 1} covers all types: {last_error}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)
    result = build_split(args.db, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("seed", "dev_tickers", "test_tickers")}))


if __name__ == "__main__":
    main()
