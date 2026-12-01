import sqlite3

import pytest

from evals.v3.structure import chunk_start_kind, structure_report


def test_jpm_mid_list_chunk_is_bullet():
    assert chunk_start_kind("•requiring the issuance of, or prohibiting ...") == "bullet"


def test_intc_mid_table_chunk_is_table_row():
    text = "Partner contributions—\xa01,511\xa0—\xa0—\xa01,511\xa0\n\nChanges"
    assert chunk_start_kind(text) == "table_row"


def test_numbered_heading_is_prose():
    assert chunk_start_kind("2025 Highlights\n\nRevenue grew.") == "prose"


def test_leading_whitespace_before_dash_bullet_is_bullet():
    assert chunk_start_kind("  - item one") == "bullet"


def test_numeric_first_line_ending_in_period_is_not_table_row():
    assert chunk_start_kind("1,511 2,000 3,000.\nmore") == "prose"


def test_numeric_first_line_ending_in_colon_is_not_table_row():
    assert chunk_start_kind("1,511 2,000 3,000:\nmore") == "prose"


def test_lowercase_start():
    assert chunk_start_kind("and then the company") == "lowercase"


def test_empty_text_is_prose():
    assert chunk_start_kind("") == "prose"


@pytest.fixture
def tmp_kb(tmp_path):
    db = tmp_path / "kb.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, text TEXT)")
    conn.executemany(
        "INSERT INTO chunks VALUES (?, ?)",
        [
            ("a", "•bullet text"),
            ("b", "1,511\xa0\xa02,000\xa0\xa03,000\xa0"),
            ("c", "lowercase start"),
            ("d", "Prose start."),
        ],
    )
    conn.commit()
    conn.close()
    return db


def test_report_counts_and_shares(tmp_kb):
    r = structure_report(tmp_kb)
    assert r["n_chunks"] == 4
    assert r["counts"] == {"bullet": 1, "table_row": 1, "lowercase": 1, "prose": 1}
    assert r["share"] == {"bullet": 0.25, "table_row": 0.25, "lowercase": 0.25, "prose": 0.25}
    assert r["meta"]["db_counts"] == {"chunks": 4}
    assert "git_commit" in r["meta"]


def test_report_empty_db_has_zero_shares(tmp_path):
    db = tmp_path / "e.sqlite"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE chunks (chunk_id TEXT, text TEXT)")
    conn.commit()
    conn.close()
    r = structure_report(db)
    assert r["n_chunks"] == 0 and r["share"]["prose"] == 0.0
