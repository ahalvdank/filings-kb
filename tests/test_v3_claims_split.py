import json
import sqlite3
from pathlib import Path

import pytest

from evals.v3.claims import split as split_mod
from evals.v3.claims.split import pick_sections, split_companies
from filings_kb.store import CLAIM_TYPES

TICKERS = ["AMD", "AMZN", "BA", "CVX", "GOOGL", "INTC", "JPM", "META", "MSFT", "NVDA", "UNH", "XOM"]
TYPES = sorted(CLAIM_TYPES)
REPO = Path(__file__).resolve().parents[1]


def _claim(ticker, acc, item, ctype):
    return {"ticker": ticker, "fiscal_year": 2024, "accession": acc, "item": item,
            "claim_type": ctype, "name": f"{acc}{item}{ctype}"}


@pytest.fixture
def fake_claims(tmp_path, monkeypatch):
    """Empty read-only-openable db; _evidence_claims is patched to synthetic claims."""
    db = tmp_path / "kb.sqlite"
    sqlite3.connect(db).close()
    claims = []
    for t in ("AAA", "BBB"):
        for s in range(30):
            for ctype in (TYPES[s % 9], TYPES[(s * 4 + 1) % 9]):
                claims.append(_claim(t, f"{t}-{s}", "1A", ctype))
    state = {"claims": claims}
    monkeypatch.setattr(split_mod, "_evidence_claims", lambda conn, **kw: state["claims"])
    return db, state


def test_split_disjoint_companies():
    dev, test = split_companies(TICKERS, seed=1)
    assert set(dev).isdisjoint(test)
    assert sorted(dev + test) == TICKERS
    assert len(dev) == len(test) == 6


def test_ticker_aliases_never_straddle():
    dev, test = split_companies(["goog", "GOOGL", "AMD", "BA"], seed=3)
    assert (dev + test).count("GOOGL") == 1
    assert "GOOG" not in dev + test
    assert sorted(dev + test) == ["AMD", "BA", "GOOGL"]


def test_deterministic_for_seed(fake_claims):
    db, _ = fake_claims
    assert split_companies(TICKERS, 7) == split_companies(list(reversed(TICKERS)), 7)
    a = pick_sections(db, ["AAA"], 12, 5, set())
    b = pick_sections(db, ["AAA"], 12, 5, set())
    assert a == b


def test_test_sections_cover_all_nine_types(fake_claims):
    db, _ = fake_claims
    secs = pick_sections(db, ["AAA", "BBB"], 12, 5, set())
    assert len(secs) == 12
    assert len({(s["accession"], s["item"]) for s in secs}) == 12
    assert set().union(*(s["claim_types"] for s in secs)) == set(CLAIM_TYPES)
    assert all(s["ticker"] in ("AAA", "BBB") for s in secs)


def test_pick_sections_raises_when_types_uncoverable(fake_claims):
    db, state = fake_claims
    state["claims"] = [c for c in state["claims"] if c["claim_type"] != TYPES[0]]
    with pytest.raises(ValueError, match="cannot cover types"):
        pick_sections(db, ["AAA", "BBB"], 12, 5, set())


def test_excluded_sections_never_picked(fake_claims):
    db, _ = fake_claims
    excl = {(f"AAA-{s}", "1A") for s in range(0, 30, 2)}
    secs = pick_sections(db, ["AAA"], 12, 5, excl)
    assert all((s["accession"], s["item"]) not in excl for s in secs)


def test_v2_audit_sections_excluded():
    sample = json.loads((REPO / "evals/v2/claim_audit/sample.json").read_text())
    expected = {(c["accession"], c["item"]) for c in sample["claims"]}
    assert split_mod.v2_audit_sections() == expected
    assert len(expected) > 0


@pytest.mark.skipif(not (REPO / "evals/v3/claims/split.json").exists(), reason="split not yet generated")
def test_frozen_split_has_no_leakage():
    d = json.loads((REPO / "evals/v3/claims/split.json").read_text())
    assert set(d["dev_tickers"]).isdisjoint(d["test_tickers"])
    assert len(d["dev_sections"]) == len(d["test_sections"]) == 12
    assert {s["ticker"] for s in d["dev_sections"]} <= set(d["dev_tickers"])
    assert {s["ticker"] for s in d["test_sections"]} <= set(d["test_tickers"])
    excl = {(a, i) for a, i in d["excluded_v2"]}
    for s in d["dev_sections"] + d["test_sections"]:
        assert (s["accession"], s["item"]) not in excl
    assert set().union(*(s["claim_types"] for s in d["test_sections"])) == set(CLAIM_TYPES)
