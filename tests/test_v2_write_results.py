"""Tests for evals.v2.write_results: the committed v2 result files and their provenance."""

import csv
import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from evals.v2 import write_results

COMMIT = "0123456789abcdef0123456789abcdef01234567"
WHEN = "2026-11-30T12:00:00+00:00"
ACC_A, ACC_B = "0000000001-25-000001", "0000000002-25-000002"


# --- fixtures ----------------------------------------------------------------------


def _chunk_ids(acc: str, item: str, n: int) -> list[str]:
    return [f"{acc}:{item}:{i:04d}" for i in range(n)]


def _write_db(path: Path, sections: dict[tuple[str, str], int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, accession TEXT, item TEXT, "
                     "ticker TEXT, fiscal_year INTEGER, start_offset INTEGER, end_offset INTEGER, "
                     "text TEXT)")
        for (acc, item), n in sections.items():
            conn.executemany("INSERT INTO chunks (chunk_id, accession, item, text) "
                             "VALUES (?, ?, ?, 't')",
                             [(cid, acc, item) for cid in _chunk_ids(acc, item, n)])
    conn.close()
    return path


def _recall_inputs(root: Path, gold: dict[str, set[str]] | None = None) -> tuple[Path, Path, Path]:
    """Two questions: q1 on a 3-chunk section, q2 on a 7-chunk section.

    q2's gold includes the 7th dense passage, found only by BM25, so one gold passage sits
    outside the dense top 5 at rank 7.
    """
    a, b = _chunk_ids(ACC_A, "Item_1A", 3), _chunk_ids(ACC_B, "Item_7", 7)
    questions = {
        "q1": {"accession": ACC_A, "item": "Item_1A", "dense_ranking": a, "bm25_top": a,
               "pooled": a},
        "q2": {"accession": ACC_B, "item": "Item_7", "dense_ranking": b,
               "bm25_top": [b[6], b[0]], "pooled": b[:5] + [b[6]]},
    }
    gold = gold if gold is not None else {"q1": {a[2]}, "q2": {b[0], b[6]}}
    d = root / "evals/v2/recall"
    d.mkdir(parents=True, exist_ok=True)
    pool = d / "pool.json"
    pool.write_text(json.dumps({"meta": {"pool_k": 5, "rank_k": 20}, "questions": questions}))
    labels = d / "labelling_sheet.csv"
    with labels.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "question", "row", "chunk_id", "passage", "relevant"])
        for qid, q in questions.items():
            for row, cid in enumerate(q["pooled"], start=1):
                w.writerow([qid, "?", row, cid, "p", "y" if cid in gold.get(qid, set()) else "n"])
    db = _write_db(root / "data/kb.sqlite", {(ACC_A, "Item_1A"): 3, (ACC_B, "Item_7"): 7})
    return pool, labels, db


def _judge_file(path: Path, verdicts: dict[str, str], costs: list[str], *, model: str,
                effort: str | None, provider: str | None) -> Path:
    lines = []
    for (unit_id, verdict), cost in zip(verdicts.items(), costs, strict=True):
        row = {"unit_id": unit_id, "verdict": verdict, "model": model, "effort": effort,
               "cost_usd": cost}
        if provider is not None:
            row["provider"] = provider
        lines.append(json.dumps(row) + "\n")
    path.write_text("".join(lines))
    return path


def _spot_sheet(path: Path, rows: dict[str, tuple[str, str]]) -> Path:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["unit_id", "sentence", "passages", "human_verdict", "note"])
        for unit_id, (label, note) in rows.items():
            w.writerow([unit_id, "s", "p", label, note])
    return path


S, P = "supported", "partial"


def _faithfulness_inputs(root: Path, spot2: dict[str, tuple[str, str]] | None = None) -> Path:
    """Five units. Flagged by some run: u2 (gpt), u3 (all), u5 (opus run 2 only).

    Both spot sheets together hold all five units; u1 and u4 pass every judge.
    """
    d = root / "evals/v2/faithfulness"
    d.mkdir(parents=True, exist_ok=True)
    ids = ["u1", "u2", "u3", "u4", "u5"]
    (d / "units.jsonl").write_text("".join(json.dumps({"unit_id": u}) + "\n" for u in ids))
    opus = dict(model="claude-opus-5-5", effort="high", provider=None)
    _judge_file(d / "judge_run1.jsonl", {"u1": S, "u2": S, "u3": P, "u4": S, "u5": S},
                ["0.1", "0.2", "0.000001", "0", "0"], **opus)
    _judge_file(d / "judge_run2.jsonl", {"u1": S, "u2": S, "u3": P, "u4": S, "u5": P},
                ["0.3", "0", "0", "0", "0"], **opus)
    _judge_file(d / "judge_gpt_run1.jsonl", {"u1": S, "u2": P, "u3": P, "u4": S, "u5": S},
                ["0.010", "0.020", "0", "0", "0"], model="gpt-6.2-sol", effort="high",
                provider="openai")
    _judge_file(d / "judge_gemini_manual.jsonl", {"u1": S, "u2": S, "u3": P, "u4": S, "u5": S},
                ["0"] * 5, model="gemini-neon", effort=None, provider="manual")
    _spot_sheet(d / "spot_sheet.csv", {"u2": (S, "fair reading"), "u3": (P, "a FAIR reading"),
                                       "u4": (S, "")})
    _spot_sheet(d / "spot_sheet_supplement.csv",
                spot2 if spot2 is not None else {"u5": (P, "unfair framing"), "u1": (P, "Fair.")})
    return d


def _audit_inputs(root: Path) -> tuple[Path, Path]:
    d = root / "evals/v2/claim_audit"
    d.mkdir(parents=True, exist_ok=True)
    sheet = d / "sheet.csv"
    with sheet.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["claim_id", "claim_type", "label", "note"])
        w.writerows([["c1", "Risk", "TP", ""], ["c2", "Risk", "TP", ""],
                     ["c3", "Risk", "TP", ""], ["c4", "Risk", "wrong_attribute", ""]])
    verbatim = d / "verbatim.json"
    verbatim.write_text(json.dumps({
        "meta": {"git_commit": "x"}, "rows_total": 10,
        "no_public_section": {"rows": 2, "claims": 1, "items": [["a", "b"]]},
        "whitespace": {"rows": 8, "rows_verbatim": 5, "not_verbatim": [{"r": 1}]},
        "fold": {"rows": 8, "rows_verbatim": 7, "not_verbatim": [{"r": 2}]},
    }))
    return sheet, verbatim


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- meta --------------------------------------------------------------------------


def test_meta_hashes_every_input_by_path_relative_to_root(tmp_path) -> None:
    a = tmp_path / "evals/x.csv"
    a.parent.mkdir(parents=True)
    a.write_text("one\n")
    b = tmp_path / "data/y.json"
    b.parent.mkdir()
    b.write_bytes(b"\x00two")

    meta = write_results.build_meta([a, b], tmp_path, COMMIT, WHEN)

    assert meta == {
        "git_commit": COMMIT, "measured_at": WHEN,
        "inputs": {"evals/x.csv": _sha(a), "data/y.json": _sha(b)},
        "labels_by": "repository author, blind (no rank, source or judge verdict shown)",
    }


def test_meta_keys_a_symlinked_input_by_its_link_path(tmp_path) -> None:
    target = tmp_path / "elsewhere" / "kb.sqlite"
    target.parent.mkdir()
    target.write_bytes(b"db")
    root = tmp_path / "repo"
    (root / "data").mkdir(parents=True)
    (root / "data/kb.sqlite").symlink_to(target)

    meta = write_results.build_meta([root / "data/kb.sqlite"], root, COMMIT, WHEN)

    assert meta["inputs"] == {"data/kb.sqlite": _sha(target)}


# --- recall ------------------------------------------------------------------------


def test_recall_result_adds_gold_outside_top5_and_section_sizes(tmp_path) -> None:
    pool, labels, db = _recall_inputs(tmp_path)

    result = write_results.recall_result(pool, labels, db, tmp_path, COMMIT, WHEN)

    assert result["recall@5"]["micro"] == pytest.approx(2 / 3)
    assert result["relevant_passages"] == 3
    assert result["gold_outside_dense_top5"] == {"count": 1, "dense_ranks": [7],
                                                 "beyond_dense_rank_k": 0}
    assert result["section_passages"] == {"q1": 3, "q2": 7}
    assert set(result["meta"]["inputs"]) == {"evals/v2/recall/pool.json",
                                             "evals/v2/recall/labelling_sheet.csv",
                                             "data/kb.sqlite"}
    assert result["meta"]["inputs"]["data/kb.sqlite"] == _sha(db)
    assert any("pooled" in c for c in result["caveats"])
    assert any("min 3" in c and "median 5" in c for c in result["caveats"])


def test_recall_result_raises_when_db_is_missing(tmp_path) -> None:
    pool, labels, db = _recall_inputs(tmp_path)
    db.unlink()
    with pytest.raises(FileNotFoundError, match="kb.sqlite"):
        write_results.recall_result(pool, labels, db, tmp_path, COMMIT, WHEN)


def test_recall_result_raises_when_a_section_has_no_chunks(tmp_path) -> None:
    pool, labels, db = _recall_inputs(tmp_path)
    with sqlite3.connect(db) as conn:
        conn.execute("DELETE FROM chunks WHERE accession = ?", (ACC_B,))
    conn.close()
    with pytest.raises(ValueError, match="q2"):
        write_results.recall_result(pool, labels, db, tmp_path, COMMIT, WHEN)


def test_recall_result_raises_when_dense_ranking_disagrees_with_section_size(tmp_path) -> None:
    pool, labels, db = _recall_inputs(tmp_path)
    with sqlite3.connect(db) as conn:
        conn.execute("INSERT INTO chunks (chunk_id, accession, item, text) VALUES (?, ?, ?, 't')",
                     (f"{ACC_A}:Item_1A:0099", ACC_A, "Item_1A"))
    conn.close()
    with pytest.raises(ValueError, match="q1"):
        write_results.recall_result(pool, labels, db, tmp_path, COMMIT, WHEN)


def test_recall_result_opens_db_read_only(tmp_path, monkeypatch) -> None:
    pool, labels, db = _recall_inputs(tmp_path)
    calls: list[tuple[tuple, dict]] = []
    real_connect = sqlite3.connect

    def recording_connect(*args, **kwargs):
        calls.append((args, kwargs))
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(write_results.sqlite3, "connect", recording_connect)
    write_results.recall_result(pool, labels, db, tmp_path, COMMIT, WHEN)

    assert len(calls) == 1
    args, kwargs = calls[0]
    assert "mode=ro" in args[0]
    assert kwargs.get("uri") is True


def test_recall_result_counts_gold_beyond_the_dense_ranking(tmp_path) -> None:
    pool, labels, db = _recall_inputs(tmp_path)
    c = _chunk_ids("0000000003-25-000003", "Item_8", 25)
    data = json.loads(pool.read_text())
    # Dense ranking keeps 20 of 25; c[21] (dense rank 22) is found only by BM25 and is gold.
    data["questions"]["q3"] = {"accession": "0000000003-25-000003", "item": "Item_8",
                               "dense_ranking": c[:20], "bm25_top": [c[21]],
                               "pooled": c[:5] + [c[21]]}
    pool.write_text(json.dumps(data))
    with labels.open("a", newline="") as f:
        w = csv.writer(f)
        for row, cid in enumerate(c[:5] + [c[21]], start=1):
            w.writerow(["q3", "?", row, cid, "p", "y" if cid in (c[0], c[21]) else "n"])
    with sqlite3.connect(db) as conn:
        conn.executemany("INSERT INTO chunks (chunk_id, accession, item, text) VALUES (?, ?, ?, 't')",
                         [(cid, "0000000003-25-000003", "Item_8") for cid in c])
    conn.close()

    result = write_results.recall_result(pool, labels, db, tmp_path, COMMIT, WHEN)

    assert result["gold_outside_dense_top5"] == {"count": 2, "dense_ranks": [7],
                                                 "beyond_dense_rank_k": 1}
    assert result["section_passages"]["q3"] == 25


def test_recall_result_raises_when_gold_is_missing_from_a_full_section_ranking(tmp_path) -> None:
    pool, labels, db = _recall_inputs(tmp_path)
    data = json.loads(pool.read_text())
    data["questions"]["q2"]["dense_ranking"] = data["questions"]["q2"]["dense_ranking"][:6]
    pool.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="q2"):
        write_results.recall_result(pool, labels, db, tmp_path, COMMIT, WHEN)


# --- claim audit -------------------------------------------------------------------


def test_claim_audit_result_adds_verbatim_counts_without_row_lists(tmp_path) -> None:
    sheet, verbatim = _audit_inputs(tmp_path)

    result = write_results.claim_audit_result(sheet, verbatim, tmp_path, COMMIT, WHEN)

    assert result["precision"] == 0.75
    assert result["failure_breakdown"]["wrong_attribute"] == 1
    assert result["standard"] == "whole record"
    assert result["verbatim"] == {
        "rows_total": 10,
        "no_public_section": {"rows": 2, "claims": 1},
        "whitespace": {"rows": 8, "rows_verbatim": 5},
        "fold": {"rows": 8, "rows_verbatim": 7},
    }
    assert set(result["meta"]["inputs"]) == {"evals/v2/claim_audit/sheet.csv",
                                             "evals/v2/claim_audit/verbatim.json"}


# --- faithfulness ------------------------------------------------------------------


def test_faithfulness_result_counts_spot_sample_over_both_sheets(tmp_path) -> None:
    d = _faithfulness_inputs(tmp_path)

    result = write_results.faithfulness_result(d, tmp_path, COMMIT, WHEN)

    assert result["spot_sample"] == {
        "n": 5, "flagged_by_any_judge": 3, "passed_by_all_judges": 2,
        "human_supported_among_flagged": 1, "human_supported_among_all_pass": 1,
    }
    # u3 "a FAIR reading" and u1 "Fair." count; u5 "unfair" is not the word "fair"; u2's
    # "fair" note is on a supported row.
    assert result["human_notes_marking_fair_reading"] == 2
    for judge in result["judges"].values():
        assert judge["spot_n"] == 5
    assert sorted(p.name for p in d.iterdir()) == [
        "judge_gemini_manual.jsonl", "judge_gpt_run1.jsonl", "judge_run1.jsonl",
        "judge_run2.jsonl", "spot_sheet.csv", "spot_sheet_supplement.csv", "units.jsonl"]


def test_faithfulness_result_per_judge_config_and_exact_cost(tmp_path) -> None:
    d = _faithfulness_inputs(tmp_path)

    judges = write_results.faithfulness_result(d, tmp_path, COMMIT, WHEN)["judges"]

    assert list(judges) == ["opus-5.5", "gpt-6.2-sol", "gemini-neon-manual"]
    opus, gpt, gemini = judges["opus-5.5"], judges["gpt-6.2-sol"], judges["gemini-neon-manual"]
    assert (opus["model"], opus["effort"], opus["provider"]) == ("claude-opus-5-5", "high",
                                                                 "anthropic")
    assert opus["cost_usd"] == "0.300001"  # Decimal sum; float would give 0.30000100000000004
    assert opus["second_run_cost_usd"] == "0.3"
    assert opus["second_run_supported"] == 3
    assert opus["supported"] == 4
    assert opus["self_agreement"]["binary_agreement"] == pytest.approx(4 / 5)
    assert (gpt["provider"], gpt["cost_usd"]) == ("openai", "0.03")  # "0.030" would be unnormalised
    assert "self_agreement" not in gpt and "second_run_supported" not in gpt
    assert (gemini["effort"], gemini["provider"], gemini["cost_usd"]) == (None, "manual", "0")


def test_faithfulness_result_meta_and_caveats(tmp_path) -> None:
    d = _faithfulness_inputs(tmp_path)

    result = write_results.faithfulness_result(d, tmp_path, COMMIT, WHEN)

    assert set(result["meta"]["inputs"]) == {
        f"evals/v2/faithfulness/{name}" for name in (
            "units.jsonl", "judge_run1.jsonl", "judge_run2.jsonl", "judge_gpt_run1.jsonl",
            "judge_gemini_manual.jsonl", "spot_sheet.csv", "spot_sheet_supplement.csv")}
    caveats = " ".join(result["caveats"])
    assert "over-represents flagged" in caveats
    assert "manual/NOTES.md" in caveats
    assert "partial" in caveats


def test_faithfulness_result_raises_when_a_flagged_unit_is_not_spot_checked(tmp_path) -> None:
    d = _faithfulness_inputs(tmp_path, spot2={"u1": (P, "")})  # u5 (flagged) left out
    with pytest.raises(ValueError, match="u5"):
        write_results.faithfulness_result(d, tmp_path, COMMIT, WHEN)


def test_faithfulness_result_raises_on_provider_mismatch(tmp_path) -> None:
    d = _faithfulness_inputs(tmp_path)
    _judge_file(d / "judge_gpt_run1.jsonl", dict.fromkeys(["u1", "u2", "u3", "u4", "u5"], S),
                ["0"] * 5, model="gpt-6.2-sol", effort="high", provider="anthropic")
    with pytest.raises(ValueError, match="provider"):
        write_results.faithfulness_result(d, tmp_path, COMMIT, WHEN)


def test_faithfulness_result_requires_provider_field_for_non_anthropic_runs(tmp_path) -> None:
    d = _faithfulness_inputs(tmp_path)
    _judge_file(d / "judge_gpt_run1.jsonl", {"u1": S, "u2": P, "u3": P, "u4": S, "u5": S},
                ["0"] * 5, model="gpt-6.2-sol", effort="high", provider=None)
    with pytest.raises(ValueError, match="provider"):
        write_results.faithfulness_result(d, tmp_path, COMMIT, WHEN)


def test_faithfulness_result_raises_on_mixed_models_in_one_run(tmp_path) -> None:
    d = _faithfulness_inputs(tmp_path)
    path = d / "judge_gpt_run1.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["model"] = "gpt-other"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="model"):
        write_results.faithfulness_result(d, tmp_path, COMMIT, WHEN)


# --- write_all ---------------------------------------------------------------------


def test_write_all_writes_three_result_files(tmp_path) -> None:
    _recall_inputs(tmp_path)
    _audit_inputs(tmp_path)
    _faithfulness_inputs(tmp_path)

    written = write_results.write_all(tmp_path, COMMIT, WHEN)

    assert [p.relative_to(tmp_path).as_posix() for p in written] == [
        "evals/v2/recall/result.json", "evals/v2/claim_audit/result.json",
        "evals/v2/faithfulness/result.json"]
    for path in written:
        text = path.read_text(encoding="utf-8")
        assert text.endswith("\n")
        assert str(tmp_path) not in text
        assert json.loads(text)["meta"]["git_commit"] == COMMIT
