import json
import sqlite3

from evals.v3.grounding import grounding_report, main


def _db(tmp_path):
    p = tmp_path / "kb.sqlite"
    c = sqlite3.connect(p)
    c.executescript(
        """
        CREATE TABLE entities (id TEXT PRIMARY KEY, type TEXT, name TEXT, aliases TEXT DEFAULT '[]',
            identifiers TEXT DEFAULT '{}', attributes TEXT DEFAULT '{}', valid_from TEXT, valid_until TEXT);
        CREATE TABLE claim_evidence (accession TEXT, item TEXT, claim_type TEXT, claim_name TEXT, content TEXT);
        CREATE TABLE filings (accession TEXT PRIMARY KEY, fiscal_year INTEGER, filed TEXT);
        INSERT INTO filings VALUES ('a1', 2025, '2026-02-25');
        INSERT INTO entities VALUES ('1','Risk','grounded','[]','{}','{"amount": "$5 million", "fiscal_year": 2025}','x',NULL);
        INSERT INTO entities VALUES ('2','Risk','ungrounded','[]','{}','{"amount": 777}','x',NULL);
        INSERT INTO entities VALUES ('3','Guidance','plain','[]','{}','{"cat": "governance"}','x',NULL);
        INSERT INTO entities VALUES ('4','Company','NVDA','[]','{}','{"n": 5}','x',NULL);
        INSERT INTO claim_evidence VALUES ('a1','1A','Risk','grounded','We lost $5 million');
        INSERT INTO claim_evidence VALUES ('a1','1A','Risk','grounded','second excerpt');
        INSERT INTO claim_evidence VALUES ('a1','1A','Risk','ungrounded','nothing numeric');
        INSERT INTO claim_evidence VALUES ('a1','1A','Guidance','plain','words');
        """
    )
    c.commit()
    c.close()
    return p


def test_report_by_type_and_total(tmp_path):
    r = grounding_report(_db(tmp_path))
    assert r["by_type"] == {
        "Risk": {"with_numeric": 2, "ungrounded": 1},
        "Guidance": {"with_numeric": 0, "ungrounded": 0},
    }
    assert r["total"]["with_numeric"] == 2
    assert r["total"]["ungrounded"] == 1
    assert r["meta"]["db_counts"]["entities"] == 4


def test_cli_writes_json(tmp_path):
    out = tmp_path / "o" / "b.json"
    main(["--db", str(_db(tmp_path)), "--out", str(out)])
    assert json.loads(out.read_text())["total"]["ungrounded"] == 1


def test_meta_records_known_artefacts(tmp_path):
    meta = grounding_report(_db(tmp_path))["meta"]
    assert "sign is not checked" in meta["known_artefacts"]
