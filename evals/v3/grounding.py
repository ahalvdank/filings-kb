"""Grounding baseline: per claim type, how many claims carry a number or date
and how many of those hold a value absent from their quoted excerpt.

Claims join to excerpts by (type, name); a claim's excerpt is all its evidence
rows joined with a space. Exempt years are the fiscal year and filing year of
the filings its evidence comes from.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from contextlib import closing
from pathlib import Path

from evals.v2.recall.pool import _connect_ro
from evals.v3.structure import _git_commit
from filings_kb.grounding import date_values, numeric_values, ungrounded

log = logging.getLogger(__name__)

KNOWN_ARTEFACTS = (
    "amount flags include unit-less-table cases (Phase C passes units_hint); "
    "sign is not checked."
)


def _filing_years(conn) -> dict[str, set[int]]:
    years: dict[str, set[int]] = {}
    for accession, fiscal_year, filed in conn.execute(
        "SELECT accession, fiscal_year, filed FROM filings"
    ):
        ys = set()
        if fiscal_year is not None:
            ys.add(int(fiscal_year))
        if filed and str(filed)[:4].isdigit():
            ys.add(int(str(filed)[:4]))
        years[accession] = ys
    return years


def grounding_report(db: Path) -> dict:
    """Per-type grounding counts over every claim that has quoted evidence.

    Returns by_type (type -> with_numeric, ungrounded), total and meta
    (git_commit, db_counts). ``total.no_evidence`` counts claims of evidenced
    types that have a number or date but no excerpt to check against.
    """
    with closing(_connect_ro(Path(db))) as conn:
        filing_years = _filing_years(conn)
        excerpts: dict[tuple[str, str], list[str]] = defaultdict(list)
        exempt: dict[tuple[str, str], set[int]] = defaultdict(set)
        for accession, claim_type, claim_name, content in conn.execute(
            "SELECT accession, claim_type, claim_name, content FROM claim_evidence "
            "ORDER BY accession, item, content"
        ):
            excerpts[(claim_type, claim_name)].append(content)
            exempt[(claim_type, claim_name)] |= filing_years.get(accession, set())
        types = sorted({t for t, _ in excerpts})
        by_type = {t: {"with_numeric": 0, "ungrounded": 0} for t in types}
        no_evidence = 0
        rows = conn.execute(
            f"SELECT id, type, name, attributes FROM entities WHERE type IN "
            f"({','.join('?' * len(types))}) ORDER BY id",
            types,
        ).fetchall()
        for entity_id, claim_type, name, raw in rows:
            try:
                attrs = json.loads(raw or "{}")
            except json.JSONDecodeError:
                log.warning("entity %s has unparseable attributes; skipped", entity_id)
                continue
            if not isinstance(attrs, dict):
                continue
            if not any(numeric_values(v) or date_values(v) for v in attrs.values()):
                continue
            key = (claim_type, name)
            if key not in excerpts:
                no_evidence += 1
                continue
            by_type[claim_type]["with_numeric"] += 1
            if ungrounded(attrs, " ".join(excerpts[key]), exempt_years=exempt[key]):
                by_type[claim_type]["ungrounded"] += 1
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
    return {
        "by_type": by_type,
        "total": {
            "with_numeric": sum(v["with_numeric"] for v in by_type.values()),
            "ungrounded": sum(v["ungrounded"] for v in by_type.values()),
            "no_evidence": no_evidence,
        },
        "meta": {
            "git_commit": _git_commit(),
            "db_counts": db_counts,
            "known_artefacts": KNOWN_ARTEFACTS,
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    report = grounding_report(args.db)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("by_type", "total")}))


if __name__ == "__main__":
    main()
