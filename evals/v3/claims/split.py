"""Phase C dev/test split, by company, so no company appears on both sides (selection rule v2).

Dev and test sections are drawn from disjoint company sets. Sections already used in the v2
claim audit are excluded from both sides. Each side must have a section per company and at least 5 claims of every claim type.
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
MAX_SECTION_CHARS = 130_000  # population p90
MIN_CLAIMS_PER_TYPE = 5
CAVEATS = [
    "sections are chosen where the production extractor found each type; "
    "production is a bake-off arm (mitigated by pooled labelling)"
]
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
    max_chars: int = MAX_SECTION_CHARS,
    min_claims_per_type: int = MIN_CLAIMS_PER_TYPE,
) -> list[dict]:
    """Choose ``n`` sections of ``tickers`` under selection rule v2.

    Eligible: not excluded and at most ``max_chars`` long. The pick has at least one section per
    company and, summed over the picked sections, at least ``min_claims_per_type`` stored claims
    of every claim type; it is completed at random to ``n``. Returns dicts with ticker,
    fiscal_year, accession, item, chars, claims, type_counts and claim_types (sorted).

    Raises:
        ValueError: if the rule cannot be met within ``n`` sections.
    """
    wanted = {_normalise(t) for t in tickers}
    with closing(_connect_ro(Path(db))) as conn:
        claims = _evidence_claims(conn)
        lengths = {(a, i): n_chars for a, i, n_chars in conn.execute(
            "SELECT accession, item, LENGTH(text) FROM sections")}
    sections: dict[tuple[str, str], dict] = {}
    for c in claims:
        key = (c["accession"], c["item"])
        ticker = _normalise(c["ticker"])
        if ticker not in wanted or key in exclude_accession_items:
            continue
        if lengths.get(key, max_chars + 1) > max_chars:
            continue
        sec = sections.setdefault(key, {
            "ticker": ticker, "fiscal_year": c["fiscal_year"],
            "accession": c["accession"], "item": c["item"], "chars": lengths[key],
            "type_counts": {}})
        sec["type_counts"][c["claim_type"]] = sec["type_counts"].get(c["claim_type"], 0) + 1

    no_section = wanted - {s["ticker"] for s in sections.values()}
    if no_section:
        raise ValueError(f"no eligible section for companies: {sorted(no_section)}")
    totals = dict.fromkeys(sorted(CLAIM_TYPES), 0)
    for sec in sections.values():
        for t, k in sec["type_counts"].items():
            totals[t] += k
    short = sorted(t for t, k in totals.items() if k < min_claims_per_type)
    if short:
        raise ValueError(f"cannot cover types: {short} (< {min_claims_per_type} eligible claims)")

    rng = random.Random(seed)
    remaining = {k: sections[k] for k in sorted(sections)}
    chosen: list[dict] = []
    have = dict.fromkeys(totals, 0)

    def take(key: tuple[str, str]) -> None:
        sec = remaining.pop(key)
        chosen.append(sec)
        for t, k in sec["type_counts"].items():
            have[t] += k

    for ticker in sorted(wanted):
        take(rng.choice([k for k, s in remaining.items() if s["ticker"] == ticker]))
    while True:
        deficit = {t: min_claims_per_type - k for t, k in have.items() if k < min_claims_per_type}
        if not deficit:
            break
        def gain(s: dict) -> int:
            return sum(min(d, s["type_counts"].get(t, 0)) for t, d in deficit.items())
        best = max(gain(s) for s in remaining.values()) if remaining else 0
        if best == 0:
            raise ValueError(f"cannot cover types: {sorted(deficit)}")
        take(rng.choice([k for k, s in remaining.items() if gain(s) == best]))
    if len(chosen) > n:
        raise ValueError(f"rule v2 needs {len(chosen)} sections, n={n}")
    for key in rng.sample(sorted(remaining), min(n - len(chosen), len(remaining))):
        take(key)
    return [
        {"ticker": s["ticker"], "fiscal_year": s["fiscal_year"], "accession": s["accession"],
         "item": s["item"], "chars": s["chars"], "claims": sum(s["type_counts"].values()),
         "type_counts": dict(sorted(s["type_counts"].items())),
         "claim_types": sorted(s["type_counts"])}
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

    A seed is rejected when either side cannot meet rule v2. ``seed`` in the result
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
        meta["rule"] = {"version": 2, "max_section_chars": MAX_SECTION_CHARS,
                        "min_claims_per_type": MIN_CLAIMS_PER_TYPE,
                        "min_sections_per_company": 1, "n": n}
        meta["caveats"] = CAVEATS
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
