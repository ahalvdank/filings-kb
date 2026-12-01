"""Frozen v2 audit failures. Each test stays a strict xfail until its phase lands.

The xfail is limited to ImportError so a bad fixture still fails loudly. When a
phase adds its function, the matching test XPASSes (strict), which fails the
suite and forces removal of the marker.
"""

import csv
import json
import re
from pathlib import Path

import pytest

from filings_kb.sections import Section

FIXTURES = Path(__file__).parent / "fixtures"
GATED_CLAIM_IDS = ("ca04", "ca07", "ca09", "ca33")
CONTROL_CLAIM_ID = "ca11"  # TP row; must pass the gate untouched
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
        accession=case["provenance"]["accession"], ticker="JPM", fiscal_year=2024,
        item="Item_1A", title="Risk Factors", text=case["section_text"],
    )
    chunks = chunk_section_structured(section, _words, max_tokens=case["max_tokens"])
    lead_in = case["lead_in"]
    orphans = [
        c for c in chunks
        if any(b in c.text for b in case["later_bullets"]) and lead_in not in c.text
    ]
    assert orphans, "fixture must force a later bullet into a chunk without the lead-in"
    for chunk in orphans:
        assert lead_in in chunk.prefix


@pytest.mark.xfail(strict=True, raises=ImportError, reason="fixed in phase T")
def test_split_table_chunks_carry_headers_and_units():
    from filings_kb.chunking import chunk_section_structured
    from filings_kb.table_render import splice_sections

    case = _chunk_case("intc_fy2025_nci_table")
    flattened = case["flattened_text"]
    # Phase T never chunks HTML: it renders the raw <table>, splices it into
    # edgartools' flattened section text, then chunks the result.
    result = splice_sections([("Item_8", flattened)], case["raw_table_html"])
    spliced = dict(result.sections)["Item_8"]
    assert "(In Millions)Ireland SCIP" not in spliced
    assert "|" in spliced, "spliced text must contain a pipe table"

    section = Section(
        accession=case["provenance"]["accession"], ticker="INTC", fiscal_year=2025,
        item="Item_8", title="Financial Statements", text=spliced,
    )
    chunks = chunk_section_structured(section, _words, max_tokens=case["max_tokens"])
    in_table = [
        c for c in chunks if any(label in c.text for label in case["row_labels"])
    ]
    assert len(in_table) > 1, "the table must split across more than one chunk"
    for chunk in in_table:
        for needle in case["must_contain_per_chunk"]:
            assert needle in chunk.prefix + chunk.text, needle
    joined = "\n".join(c.prefix + c.text for c in in_table)
    for needle in case["must_appear_somewhere"]:
        assert needle in joined, needle


# Contract (spec 5.1): every number or date in a claim's attributes must appear
# in the excerpt or within ONE SENTENCE either side of it in the source section;
# `section_text` only locates that +-1-sentence window. Keys below are audited
# as unsupported and are absent from that window (checked by the precondition
# in the test with the existing `ungrounded`), so the gate must flag or drop them.
# ca04 "category" is non-numeric and outside a numeric gate. ca33 is a
# wrong-attribution error; grounding alone is not expected to gate it, so only
# presence is checked. Every value in the full section would pass a
# whole-section presence check, which is NOT the contract.
MUST_FLAG_KEYS = {
    "ca04": {"related_transaction"},
    "ca07": {
        "espp_proceeds_usd", "espp_shares_purchased_millions",
        "rsu_psu_units_outstanding_millions", "unrecognized_compensation_usd",
    },
    "ca09": {
        "purchase_price_usd", "goodwill_assigned_usd",
        "revenue_contribution_since_acquisition_usd",
        "operating_loss_since_acquisition_usd",
    },
}
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\u201c\"])|\n\s*\n")


def _sentence_window(section_text: str, excerpt: str) -> str:
    """The excerpt's sentence(s) plus one sentence either side, from the section."""
    start = section_text.index(excerpt)
    bounds = [0] + [m.end() for m in _SENTENCE_END.finditer(section_text)] + [len(section_text)]
    first = max(i for i, b in enumerate(bounds) if b <= start)
    last = min(i for i, b in enumerate(bounds) if b >= start + len(excerpt))
    return section_text[bounds[max(first - 1, 0)]:bounds[min(last + 1, len(bounds) - 1)]]


@pytest.mark.xfail(strict=True, raises=ImportError, reason="fixed in phase C")
def test_v2_failed_claims_are_gated_or_corrected():
    with (FIXTURES / "v2_claims.csv").open(newline="") as f:
        rows = {r["claim_id"]: r for r in csv.DictReader(f)}
    sections = json.loads((FIXTURES / "v2_claim_sections.json").read_text())
    assert set(rows) == ALL_CLAIM_IDS | {CONTROL_CLAIM_ID}

    from filings_kb.grounding import ungrounded

    def exempt(claim_id):
        sec = sections[claim_id]
        return {sec["fiscal_year"], int(sec["filed"][:4])}

    # Fixture precondition: the named keys really are absent from the window.
    for claim_id, keys in MUST_FLAG_KEYS.items():
        row = rows[claim_id]
        window = _sentence_window(sections[claim_id]["text"], row["excerpt"])
        flagged = ungrounded(
            json.loads(row["attributes_json"]), window, exempt_years=exempt(claim_id)
        )
        assert keys <= set(flagged), (claim_id, keys - set(flagged))

    from filings_kb.grounding import gate_claim  # ImportError until phase C

    def gate(claim_id):
        row, sec = rows[claim_id], sections[claim_id]
        attributes = json.loads(row["attributes_json"])
        result = gate_claim(
            attributes, row["excerpt"], sec["text"], exempt_years=exempt(claim_id)
        )
        return attributes, result

    for claim_id in GATED_CLAIM_IDS:
        attributes, result = gate(claim_id)
        assert result is not None, claim_id  # ca04/ca09/ca33: presence only
        for key in sorted(MUST_FLAG_KEYS.get(claim_id, ())):
            dropped = key not in result.attributes
            assert key in result.ungrounded or dropped, (claim_id, key)

    attributes, result = gate(CONTROL_CLAIM_ID)  # TP control must stay clean
    assert result.ungrounded == []
    assert result.attributes == attributes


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
