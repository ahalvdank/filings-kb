"""Write the committed v2 eval results from the committed inputs.

Usage: ``python -m evals.v2.write_results``

Recomputes and writes ``evals/v2/recall/result.json``, ``evals/v2/claim_audit/result.json``
and ``evals/v2/faithfulness/result.json``. Each carries ``meta``: the git commit, the UTC
time of measurement, and the sha256 of every file read, keyed by its path relative to the
repository root. No model is called. The recall result also counts each question's section
passages, so it needs ``data/kb.sqlite`` (built by ``make ingest``), opened read-only.

The ingest-cost result is not written here: its inputs are private logs.
"""

import csv
import hashlib
import json
import re
import sqlite3
import statistics
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from evals.v2.eval_claim_audit import score_claim_audit
from evals.v2.eval_faithfulness import evaluate_faithfulness_v2, human_verdicts, judge_verdicts
from evals.v2.eval_recall import evaluate_pooled_recall, read_labels

LABELS_BY = "repository author, blind (no rank, source or judge verdict shown)"
TOP_K = 5


@dataclass(frozen=True)
class JudgeRun:
    """One judge's run file(s) under ``evals/v2/faithfulness`` and its expected provider."""

    name: str
    run_file: str
    provider: str
    second_run_file: str | None = None


JUDGES = (
    JudgeRun("opus-5.5", "judge_run1.jsonl", "anthropic", second_run_file="judge_run2.jsonl"),
    JudgeRun("gpt-6.2-sol", "judge_gpt_run1.jsonl", "openai"),
    JudgeRun("gemini-neon-manual", "judge_gemini_manual.jsonl", "manual"),
)
SPOT_SHEETS = ("spot_sheet.csv", "spot_sheet_supplement.csv")


def sha256_file(path: Path) -> str:
    """Hex sha256 of a file's bytes (a symlink is followed)."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_meta(inputs: Sequence[Path], root: Path, git_commit: str, measured_at: str) -> dict:
    """Provenance block. Inputs are keyed by their path under ``root``, never resolved, so a
    symlinked input (``data/kb.sqlite``) is named by its link, not by where it points."""
    return {
        "git_commit": git_commit,
        "measured_at": measured_at,
        "inputs": {path.relative_to(root).as_posix(): sha256_file(path) for path in inputs},
        "labels_by": LABELS_BY,
    }


def _section_sizes(db: Path, sections: dict[str, tuple[str, str]]) -> dict[str, int]:
    """Chunk count of each question's ``(accession, item)``, from the store opened read-only.

    Raises:
        FileNotFoundError: if ``db`` does not exist (or is a broken symlink).
        ValueError: if a question's section has no chunks.
    """
    if not db.is_file():
        raise FileNotFoundError(f"{db} not found; build it with `make ingest`")
    conn = sqlite3.connect(f"{db.absolute().as_uri()}?mode=ro", uri=True)
    try:
        sizes = {qid: conn.execute("SELECT COUNT(*) FROM chunks WHERE accession = ? AND item = ?",
                                   (acc, item)).fetchone()[0]
                 for qid, (acc, item) in sections.items()}
    finally:
        conn.close()
    empty = sorted(qid for qid, n in sizes.items() if n == 0)
    if empty:
        raise ValueError(f"no chunks in the store for the sections of questions {empty}")
    return sizes


def recall_result(pool_json: Path, labels_csv: Path, db: Path, root: Path, git_commit: str,
                  measured_at: str) -> dict:
    """Pooled recall plus the dense ranks of gold passages outside the top 5 and section sizes.

    Raises:
        FileNotFoundError: if the store is missing.
        ValueError: if a gold passage is missing from a dense ranking that covers its whole
            section (shorter than ``rank_k``), a section has no chunks, or a dense ranking's
            length disagrees with its section's size.
    """
    pool = json.loads(pool_json.read_text(encoding="utf-8"))
    questions, rank_k = pool["questions"], pool["meta"]["rank_k"]
    result = evaluate_pooled_recall(pool_json, labels_csv)
    labels = read_labels(labels_csv)

    outside: list[int] = []
    beyond_rank_k = 0
    for qid, q in questions.items():
        for cid in q["pooled"]:
            if not labels[(qid, cid)]:
                continue
            if cid not in q["dense_ranking"]:
                if len(q["dense_ranking"]) < rank_k:
                    raise ValueError(f"{qid}: gold passage {cid} is not in a dense ranking that "
                                     f"covers the whole section")
                beyond_rank_k += 1
                continue
            rank = q["dense_ranking"].index(cid) + 1
            if rank > TOP_K:
                outside.append(rank)

    sizes = _section_sizes(db, {qid: (q["accession"], q["item"]) for qid, q in questions.items()})
    for qid, q in questions.items():
        if len(q["dense_ranking"]) != min(sizes[qid], rank_k):
            raise ValueError(f"{qid}: dense ranking has {len(q['dense_ranking'])} passages but "
                             f"the section has {sizes[qid]} (ranking keeps up to {rank_k})")
    values = list(sizes.values())
    smallest = min(values)
    at_or_below = sum(n <= rank_k for n in values)

    result["gold_outside_dense_top5"] = {"count": len(outside) + beyond_rank_k,
                                         "dense_ranks": sorted(outside),
                                         "beyond_dense_rank_k": beyond_rank_k}
    result["section_passages"] = sizes
    result["caveats"] = [
        "The gold set is pooled: the dense top 5 and the BM25 top 5 of each question, labelled "
        "by hand. Recall is measured against that pooled gold set, so a relevant passage that "
        "neither search ranked in its top 5 is not counted.",
        f"Recall@{rank_k} is structurally high where a section has few passages, because the "
        f"top {rank_k} then covers much of the section. Section size: min {smallest}, median "
        f"{statistics.median(values):g}, max {max(values)} passages. The top {rank_k} covers "
        f"{min(rank_k, smallest) / smallest:.0%} of the smallest section. {at_or_below} of "
        f"{len(values)} sections have {rank_k} or fewer passages, where recall@{rank_k} is 1.0 "
        f"by construction. Because the pool includes the dense top {TOP_K} itself, every miss "
        f"is a passage BM25 found that the dense retriever ranked lower.",
    ]
    result["meta"] = build_meta([pool_json, labels_csv, db], root, git_commit, measured_at)
    return result


def _verbatim_summary(verbatim: dict) -> dict:
    """Counts from ``verbatim.json``: every scalar, without the row lists or its own meta."""
    return {key: ({k: v for k, v in value.items() if not isinstance(v, list)}
                  if isinstance(value, dict) else value)
            for key, value in verbatim.items() if key != "meta"}


def claim_audit_result(sheet_csv: Path, verbatim_json: Path, root: Path, git_commit: str,
                       measured_at: str) -> dict:
    """Audit precision, Wilson interval and breakdown, plus the verbatim excerpt counts."""
    result = score_claim_audit(sheet_csv)
    result["standard"] = "whole record"
    result["verbatim"] = _verbatim_summary(json.loads(verbatim_json.read_text(encoding="utf-8")))
    result["meta"] = build_meta([sheet_csv, verbatim_json], root, git_commit, measured_at)
    return result


def _run_config(path: Path, expected_provider: str) -> dict:
    """``model``, ``effort``, ``provider`` and exact ``cost_usd`` of one judge run file.

    A row without ``provider`` is an Anthropic row (judge.py writes the field for other
    providers only), so a missing field is accepted only when Anthropic is expected.

    Raises:
        ValueError: if the file mixes models or efforts, or names an unexpected provider.
    """
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    config: dict = {}
    for field in ("model", "effort"):
        values = {r[field] for r in rows}
        if len(values) != 1:
            raise ValueError(f"{path.name}: expected one {field}, found {sorted(map(str, values))}")
        config[field] = values.pop()
    providers = {r.get("provider", "anthropic") for r in rows}
    if providers != {expected_provider}:
        raise ValueError(f"{path.name}: provider {sorted(providers)} is not {expected_provider!r}")
    config["provider"] = expected_provider
    config["cost_usd"] = f"{sum((Decimal(r['cost_usd']) for r in rows), Decimal(0)).normalize():f}"
    return config


def faithfulness_result(directory: Path, root: Path, git_commit: str, measured_at: str) -> dict:
    """Per-judge scores against the combined spot sheets, the spot-sample split and costs.

    Raises:
        ValueError: if a run file is inconsistent, a unit is labelled twice, or a unit that
            some judge flagged is missing from the spot sheets.
    """
    units = directory / "units.jsonl"
    spots = [directory / name for name in SPOT_SHEETS]
    run_paths = [directory / f for j in JUDGES
                 for f in (j.run_file, j.second_run_file) if f is not None]

    judges: dict[str, dict] = {}
    for j in JUDGES:
        run = directory / j.run_file
        second = directory / j.second_run_file if j.second_run_file else None
        config = _run_config(run, j.provider)
        scores = evaluate_faithfulness_v2(run, spots, second_run=second, expected_units=units)
        if second is not None:
            config["second_run_cost_usd"] = _run_config(second, j.provider)["cost_usd"]
            config["second_run_supported"] = evaluate_faithfulness_v2(second)["supported"]
        judges[j.name] = scores | config

    verdicts = [judge_verdicts(p) for p in run_paths]
    flagged = {u for run in verdicts for u, v in run.items() if v != "supported"}
    humans = human_verdicts(spots, verdicts[0])
    unchecked = sorted(flagged - set(humans))
    if unchecked:
        raise ValueError(f"units flagged by a judge are not in the spot sheets: {unchecked[:5]}")
    all_pass = set(humans) - flagged
    notes = _spot_notes(spots)
    fair = sum(1 for u, label in humans.items()
               if label != "supported" and re.search(r"\bfair\b", notes[u], re.IGNORECASE))

    return {
        "judges": judges,
        "spot_sample": {
            "n": len(humans),
            "flagged_by_any_judge": len(flagged),
            "passed_by_all_judges": len(all_pass),
            "human_supported_among_flagged": sum(humans[u] == "supported" for u in flagged),
            "human_supported_among_all_pass": sum(humans[u] == "supported" for u in all_pass),
        },
        "human_notes_marking_fair_reading": fair,
        "caveats": [
            "The spot sample over-represents flagged sentences: it holds every sentence any "
            "judge run flagged, plus the sentences that remain from a seeded sample of 15 that "
            f"Opus run 1 passed ({len(all_pass)} that every judge passed). Agreement with the "
            "human labels describes this sample, not all 126 sentences.",
            "The Gemini run is manual: one conversation, with its input split in two after the "
            "first part was cut off by the input limit (see manual/NOTES.md).",
            "The partial verdict counts as not supported, for the judges and the human labels.",
        ],
        "meta": build_meta([units, *run_paths, *spots], root, git_commit, measured_at),
    }


def _spot_notes(spots: Sequence[Path]) -> dict[str, str]:
    """``unit_id -> note`` across the spot sheets."""
    notes: dict[str, str] = {}
    for path in spots:
        with path.open(newline="", encoding="utf-8") as f:
            notes |= {row["unit_id"]: row.get("note") or "" for row in csv.DictReader(f)}
    return notes


def _write_json(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def write_all(root: Path, git_commit: str, measured_at: str) -> list[Path]:
    """Write the three result files under ``root`` and return their paths."""
    v2 = root / "evals" / "v2"
    recall = recall_result(v2 / "recall" / "pool.json", v2 / "recall" / "labelling_sheet.csv",
                           root / "data" / "kb.sqlite", root, git_commit, measured_at)
    audit = claim_audit_result(v2 / "claim_audit" / "sheet.csv",
                               v2 / "claim_audit" / "verbatim.json", root, git_commit, measured_at)
    faith = faithfulness_result(v2 / "faithfulness", root, git_commit, measured_at)
    return [_write_json(v2 / "recall" / "result.json", recall),
            _write_json(v2 / "claim_audit" / "result.json", audit),
            _write_json(v2 / "faithfulness" / "result.json", faith)]


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                            capture_output=True, text=True).stdout.strip()
    for path in write_all(root, commit, datetime.now(UTC).isoformat()):
        print(path.relative_to(root))


if __name__ == "__main__":
    main()
