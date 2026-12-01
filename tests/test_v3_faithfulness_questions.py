"""The fresh v3 faithfulness question set: loadable, balanced, covered by the store, and
disjoint from config/questions.yaml (the questions v2 was judged on)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
import yaml

from evals.v3.recall.build import check_disjoint
from filings_kb.answer import CATEGORIES, QUESTIONS_PATH, load_questions

FAITHFULNESS = Path(__file__).resolve().parents[1] / "evals" / "v3" / "faithfulness"
# Andrew's review renames the draft to questions.yaml; the test follows it.
QUESTIONS = next(p for p in (FAITHFULNESS / "questions.yaml", FAITHFULNESS / "questions_draft.yaml")
                 if p.exists())
KB = Path(__file__).resolve().parents[1] / "data" / "kb.sqlite"
MIN_SECTION_CHARS = 2000  # excludes the incorporated-by-reference stubs
TABLE_ITEMS = {"Item_7_MDA", "Item_8"}


@pytest.fixture(scope="module")
def specs() -> list:
    return load_questions(QUESTIONS).questions


def test_draft_loads_with_twelve_valid_questions(specs: list) -> None:
    assert len(specs) == 12
    assert len({q.slug for q in specs}) == 12
    assert {q.category for q in specs} <= set(CATEGORIES)
    assert {q.category for q in specs} == set(CATEGORIES)


def test_six_comparative_and_six_single_filing(specs: list) -> None:
    assert sum(len(q.filings) > 1 for q in specs) == 6
    assert sum(len(q.filings) == 1 for q in specs) == 6


def test_at_least_two_questions_need_item_7_or_8_tables(specs: list) -> None:
    assert sum(bool(TABLE_ITEMS & set(q.items)) for q in specs) >= 2


def test_questions_are_disjoint_from_the_v2_set(specs: list) -> None:
    def rows(path: Path, key: str) -> list[dict]:
        return [{"id": q[key], "question": q["question"]}
                for q in yaml.safe_load(path.read_text(encoding="utf-8"))["questions"]]

    assert check_disjoint(rows(QUESTIONS, "slug"), rows(QUESTIONS_PATH, "slug")) == []


@pytest.mark.skipif(not KB.exists(), reason="shared store data/kb.sqlite not present")
def test_every_named_section_exists_in_the_store(specs: list) -> None:
    con = sqlite3.connect(f"file:{KB}?mode=ro", uri=True)
    try:
        missing = []
        for q in specs:
            for ticker, fy in q.filings:
                for item in q.items:
                    row = con.execute(
                        "select length(text) from sections where ticker=? and fiscal_year=? "
                        "and item=?", (ticker, fy, item)).fetchone()
                    if row is None or row[0] < MIN_SECTION_CHARS:
                        missing.append((q.slug, ticker, fy, item, row))
    finally:
        con.close()
    assert missing == []
