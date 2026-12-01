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


def _claim(ticker, acc, item, ctype, k=0):
    return {"ticker": ticker, "fiscal_year": 2024, "accession": acc, "item": item,
            "claim_type": ctype, "name": f"{acc}{item}{ctype}{k}"}


@pytest.fixture
def fake_claims(tmp_path, monkeypatch):
    """Sections-only db; _evidence_claims is patched to synthetic claims (state["claims"])."""
    db = tmp_path / "kb.sqlite"
    state = {"claims": [], "lengths": {}}
    for t in ("AAA", "BBB"):
        for s in range(30):
            for ctype in (TYPES[s % 9], TYPES[(s * 4 + 1) % 9]):
                for k in range(3):
                    state["claims"].append(_claim(t, f"{t}-{s}", "1A", ctype, k))
            state["lengths"][(f"{t}-{s}", "1A")] = 50_000
    monkeypatch.setattr(split_mod, "_evidence_claims", lambda conn, **kw: state["claims"])
    state["db"] = db

    def write():
        conn = sqlite3.connect(db)
        conn.execute("DROP TABLE IF EXISTS sections")
        conn.execute("CREATE TABLE sections (accession TEXT, item TEXT, text TEXT)")
        conn.executemany("INSERT INTO sections VALUES (?,?,?)",
                         [(a, i, "x" * n) for (a, i), n in state["lengths"].items()])
        conn.commit()
        conn.close()
    state["write"] = write
    write()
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
    state["write"]()
    with pytest.raises(ValueError, match="cannot cover types"):
        pick_sections(db, ["AAA", "BBB"], 12, 5, set())


def test_sections_over_char_cap_never_picked(fake_claims):
    db, state = fake_claims
    for s in range(0, 30, 2):
        state["lengths"][(f"AAA-{s}", "1A")] = 130_001
    state["write"]()
    secs = pick_sections(db, ["AAA"], 12, 5, set())
    assert all(s["chars"] <= 130_000 for s in secs)
    assert all(int(s["accession"].split("-")[1]) % 2 == 1 for s in secs)


def test_section_at_cap_is_eligible(fake_claims):
    db, state = fake_claims
    for key in state["lengths"]:
        state["lengths"][key] = 130_000
    state["write"]()
    assert len(pick_sections(db, ["AAA"], 12, 5, set())) == 12


def test_every_company_gets_a_section(fake_claims):
    db, _ = fake_claims
    for seed in range(20):
        secs = pick_sections(db, ["AAA", "BBB"], 12, seed, set())
        assert {s["ticker"] for s in secs} == {"AAA", "BBB"}


def test_company_without_eligible_section_raises(fake_claims):
    db, state = fake_claims
    for key in state["lengths"]:
        if key[0].startswith("BBB"):
            state["lengths"][key] = 200_000
    state["write"]()
    with pytest.raises(ValueError, match="no eligible section"):
        pick_sections(db, ["AAA", "BBB"], 12, 5, set())


def test_each_type_has_at_least_five_claims(fake_claims):
    db, _ = fake_claims
    for seed in range(20):
        secs = pick_sections(db, ["AAA", "BBB"], 12, seed, set())
        for t in TYPES:
            assert sum(s["type_counts"].get(t, 0) for s in secs) >= 5, (seed, t)
        assert all(s["claims"] == sum(s["type_counts"].values()) for s in secs)


def test_type_with_four_eligible_claims_raises(fake_claims):
    db, state = fake_claims
    keep, rare = [], 0
    for c in state["claims"]:
        if c["claim_type"] == TYPES[0]:
            rare += 1
            if rare > 4:
                continue
        keep.append(c)
    state["claims"] = keep
    with pytest.raises(ValueError, match="cannot cover types"):
        pick_sections(db, ["AAA", "BBB"], 12, 5, set())


def test_rule_needing_more_than_n_sections_raises(fake_claims):
    db, _ = fake_claims
    with pytest.raises(ValueError, match="needs"):
        pick_sections(db, ["AAA", "BBB"], 2, 5, set())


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
def test_frozen_split_meets_rule_v2_and_has_no_leakage():
    d = json.loads((REPO / "evals/v3/claims/split.json").read_text())
    rule = d["meta"]["rule"]
    assert rule == {"version": 2, "max_section_chars": 130000, "min_claims_per_type": 5,
                    "min_sections_per_company": 1, "n": 12}
    assert d["meta"]["dirty"] is False
    assert d["meta"]["caveats"]
    assert set(d["dev_tickers"]).isdisjoint(d["test_tickers"])
    excl = {(a, i) for a, i in d["excluded_v2"]}
    for side in ("dev", "test"):
        secs = d[f"{side}_sections"]
        assert len(secs) == rule["n"]
        assert len({(s["accession"], s["item"]) for s in secs}) == rule["n"]
        assert {s["ticker"] for s in secs} == set(d[f"{side}_tickers"])
        for s in secs:
            assert s["chars"] <= rule["max_section_chars"]
            assert (s["accession"], s["item"]) not in excl
            assert s["claims"] == sum(s["type_counts"].values())
        for t in CLAIM_TYPES:
            total = sum(s["type_counts"].get(t, 0) for s in secs)
            assert total >= rule["min_claims_per_type"], (side, t, total)
