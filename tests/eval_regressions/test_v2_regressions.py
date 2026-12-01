"""Frozen v2 audit failures. Each test stays a strict xfail until its phase lands.

The xfail is limited to ImportError so a bad fixture still fails loudly. When a
phase adds its function, the matching test XPASSes (strict), which fails the
suite and forces removal of the marker.
"""

import csv
import json
from pathlib import Path

import pytest

from filings_kb.sections import Section

FIXTURES = Path(__file__).parent / "fixtures"
GATED_CLAIM_IDS = ("ca04", "ca07", "ca09", "ca33")
ALL_CLAIM_IDS = {"ca04", "ca07", "ca09", "ca12", "ca21", "ca22", "ca23", "ca33"}


def _words(text: str) -> int:
    return len(text.split())


def _chunk_case(name: str) -> dict:
    cases = json.loads((FIXTURES / "v2_chunks.json").read_text())
    return next(c for c in cases if c["case"] == name)


@pytest.mark.xfail(strict=True, raises=ImportError, reason="fixed in phase T")
def test_list_continuation_carries_lead_in():
    from filings_kb.chunking import chunk_section_structured

    case = _chunk_case("jpm_fy2024_list")
    section = Section(
        accession="0000019617-25-000270", ticker="JPM", fiscal_year=2024,
        item="Item_1A", title="Risk Factors", text=case["section_text"],
    )
    chunks = chunk_section_structured(section, _words)
    holders = [c for c in chunks if case["continuation_starts"] in c.text]
    assert holders, "no chunk contains the list continuation"
    for chunk in holders:
        assert case["lead_in"] in chunk.prefix + chunk.text


@pytest.mark.xfail(strict=True, raises=ImportError, reason="fixed in phase T")
def test_split_table_chunks_carry_headers_and_units():
    from filings_kb.chunking import chunk_section_structured

    case = _chunk_case("intc_fy2025_nci_table")
    section = Section(
        accession="0000050863-26-000011", ticker="INTC", fiscal_year=2025,
        item="Item_8", title="Financial Statements", text=case["section_html"],
    )
    chunks = chunk_section_structured(section, _words, max_tokens=128)
    assert len(chunks) > 1, "fixture must be large enough to split"
    for chunk in chunks:
        for needle in case["must_contain"]:
            assert needle in chunk.prefix + chunk.text


@pytest.mark.xfail(strict=True, raises=ImportError, reason="fixed in phase C")
def test_v2_failed_claims_are_gated_or_corrected():
    import json as _json

    from filings_kb.grounding import gate_claim

    with (FIXTURES / "v2_claims.csv").open(newline="") as f:
        rows = {r["claim_id"]: r for r in csv.DictReader(f)}
    assert set(rows) == ALL_CLAIM_IDS
    for claim_id in GATED_CLAIM_IDS:
        row = rows[claim_id]
        attributes = _json.loads(row["attributes_json"])
        # The fixture keeps the audit's paragraph window, not the full section.
        result = gate_claim(
            attributes, row["excerpt"], row["paragraph"], exempt_years=set()
        )
        dropped = [k for k in attributes if k not in result.attributes]
        assert result.ungrounded or dropped, claim_id


@pytest.mark.xfail(strict=True, raises=ImportError, reason="fixed in phase A")
def test_linter_flags_and_clears():
    from filings_kb.citation_lint import lint_sentence

    cases = json.loads((FIXTURES / "v2_linter_cases.json").read_text())
    assert {c["expect"] for c in cases} == {"flag", "clean"}
    for case in cases:
        cites = [(c["ticker"], c["fiscal_year"]) for c in case["cites"]]
        violations = lint_sentence(case["sentence"], cites)
        if case["expect"] == "flag":
            assert violations, case["unit_id"]
        else:
            assert violations == [], case["unit_id"]
