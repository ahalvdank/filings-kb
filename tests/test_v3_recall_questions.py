"""Contract for the v3 recall question set: disjoint from v2, frozen before labelling."""

import subprocess
from pathlib import Path

import pytest
import yaml

from evals.v3.recall.build import assert_frozen, check_disjoint, main

REPO = Path(__file__).resolve().parents[1]
V2_QUESTIONS = REPO / "evals/v2/recall/questions.yaml"
V3_CLAUDE = REPO / "evals/v3/recall/questions_claude.yaml"
V3_FROZEN = REPO / "evals/v3/recall/questions.yaml"


def load(path: Path) -> list[dict]:
    return yaml.safe_load(path.read_text())["questions"]


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def tmp_git_repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "t")
    _git(tmp_path, "config", "commit.gpgsign", "false")
    return tmp_path


class TestCheckDisjoint:
    def test_flags_paraphrase(self):
        v2 = [{"id": "c01", "question": "What does AMD say about export restrictions on MI308?"}]
        v3 = [{"id": "v3c01", "question": "What does AMD say about export restrictions on the MI308?"}]
        violations = check_disjoint(v3, v2)
        assert len(violations) == 1
        assert "v3c01" in violations[0] and "c01" in violations[0]

    def test_flags_id_collision_even_when_text_differs(self):
        v2 = [{"id": "c01", "question": "alpha beta gamma"}]
        v3 = [{"id": "c01", "question": "completely different words here"}]
        assert len(check_disjoint(v3, v2)) == 1

    def test_passes_unrelated_questions(self):
        v2 = [{"id": "c01", "question": "What does AMD say about export restrictions on MI308?"}]
        v3 = [{"id": "v3c01", "question": "How much did Boeing's backlog convert to revenue?"}]
        assert check_disjoint(v3, v2) == []

    def test_jaccard_boundary_is_inclusive_at_half(self):
        # tokens {a,b} vs {a,b,c,d}: Jaccard = 2/4 = 0.5 -> violation
        assert len(check_disjoint([{"id": "x", "question": "a b"}], [{"id": "y", "question": "a b c d"}])) == 1
        # tokens {a,b} vs {a,b,c,d,e}: 2/5 = 0.4 -> ok
        assert check_disjoint([{"id": "x", "question": "a b"}], [{"id": "y", "question": "a b c d e"}]) == []

    def test_ignores_case_and_punctuation(self):
        v2 = [{"id": "c01", "question": "How did Boeing's CREDIT ratings change?"}]
        v3 = [{"id": "v3c01", "question": "how did boeing's credit ratings change"}]
        assert len(check_disjoint(v3, v2)) == 1

    def test_empty_inputs(self):
        assert check_disjoint([], []) == []


class TestAssertFrozen:
    def test_returns_commit_sha_for_clean_tracked_file(self, tmp_git_repo: Path):
        f = tmp_git_repo / "q.yaml"
        f.write_text("questions: []\n")
        _git(tmp_git_repo, "add", "q.yaml")
        _git(tmp_git_repo, "commit", "-q", "-m", "freeze")
        assert assert_frozen(f) == _git(tmp_git_repo, "rev-parse", "HEAD")

    def test_raises_on_dirty(self, tmp_git_repo: Path):
        f = tmp_git_repo / "q.yaml"
        f.write_text("questions: []\n")
        _git(tmp_git_repo, "add", "q.yaml")
        _git(tmp_git_repo, "commit", "-q", "-m", "freeze")
        f.write_text("questions: [changed]\n")
        with pytest.raises(RuntimeError, match="uncommitted"):
            assert_frozen(f)

    def test_raises_on_untracked(self, tmp_git_repo: Path):
        f = tmp_git_repo / "q.yaml"
        f.write_text("questions: []\n")
        with pytest.raises(RuntimeError):
            assert_frozen(f)

    def test_raises_on_staged_but_uncommitted(self, tmp_git_repo: Path):
        f = tmp_git_repo / "q.yaml"
        f.write_text("questions: []\n")
        _git(tmp_git_repo, "add", "q.yaml")
        with pytest.raises(RuntimeError):
            assert_frozen(f)


class TestClaudeCandidates:
    def test_disjoint_from_v2(self):
        assert check_disjoint(load(V3_CLAUDE), load(V2_QUESTIONS)) == []

    def test_thirty_candidates_with_v3c_ids_and_full_fields(self):
        qs = load(V3_CLAUDE)
        assert [q["id"] for q in qs] == [f"v3c{i:02d}" for i in range(1, 31)]
        for q in qs:
            assert set(q) == {"id", "ticker", "fiscal_year", "item", "kind", "question"}
            assert q["kind"] in {"fact", "thematic"}
            assert q["question"].strip().endswith("?")

    def test_balanced_kinds(self):
        kinds = [q["kind"] for q in load(V3_CLAUDE)]
        assert kinds.count("fact") == 15 and kinds.count("thematic") == 15

    def test_scopes_unique_and_not_reused_from_v2(self):
        qs = load(V3_CLAUDE)
        scopes = [(q["ticker"], q["fiscal_year"], q["item"]) for q in qs]
        assert len(set(scopes)) == len(scopes)
        v2_scopes = {(q["ticker"], q["fiscal_year"], q["item"]) for q in load(V2_QUESTIONS)}
        assert not set(scopes) & v2_scopes

    def test_spread_rules_from_brief(self):
        qs = load(V3_CLAUDE)
        tickers = [q["ticker"] for q in qs]
        assert len(set(tickers)) >= 10
        assert max(tickers.count(t) for t in set(tickers)) <= 4
        assert len({q["item"] for q in qs}) >= 4
        # at least 6 questions from fiscal years before each company's latest (2025; 2026 for NVDA/MSFT)
        latest = {"NVDA": 2026, "MSFT": 2026}
        assert sum(q["fiscal_year"] < latest.get(q["ticker"], 2025) for q in qs) >= 6

    def test_most_candidates_target_table_sections(self):
        qs = load(V3_CLAUDE)
        tabular = [q for q in qs if q["item"] in {"Item_7_MDA", "Item_8", "Item_15"}]
        assert len(tabular) >= 18


@pytest.mark.skipif(not V3_FROZEN.exists(), reason="questions.yaml is picked and frozen by the owner later")
def test_v3_questions_disjoint_from_v2():
    assert check_disjoint(load(V3_FROZEN), load(V2_QUESTIONS)) == []


class TestMainRefusesUnfrozen:
    def test_untracked_questions_file_raises_and_writes_nothing(self, tmp_git_repo: Path):
        (tmp_git_repo / "questions.yaml").write_text("questions: []\n")
        with pytest.raises(RuntimeError, match="uncommitted"):
            main(["--db", "unused.sqlite", "--chroma", "unused", "--out-dir", str(tmp_git_repo)])
        assert not (tmp_git_repo / "pool.json").exists()
        assert not (tmp_git_repo / "labelling_sheet.csv").exists()
