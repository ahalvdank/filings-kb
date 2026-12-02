"""Tests for the claude-CLI judge client. A fake runner stands in for the subprocess."""

import json
import subprocess
from decimal import Decimal
from pathlib import Path

import pytest

from evals.v2.faithfulness import judge
from evals.v3.faithfulness import judge_cli
from evals.v3.faithfulness.judge_cli import ClaudeCliClient

UNIT = {"unit_id": "u:p1u1", "slug": "u", "sentence": "Revenue was $5.5 billion.", "cites": [1],
        "passages": [{"cite": 1, "chunk_id": "c1", "ticker": "NVDA", "fiscal_year": 2026,
                      "form": "10-K", "item": "Item_1A", "text": "passage one"}]}
USAGE = {"input_tokens": 10, "output_tokens": 20, "cache_read_input_tokens": 3,
         "cache_creation_input_tokens": 4}
VERDICT = {"verdict": "supported", "unsupported_span": None}


FIXTURE = Path(__file__).parent / "fixtures" / "judge_cli_raw_stdout.json"


def _cli_json(**over) -> dict:
    """The real CLI success result (captured fixture) with ``over`` applied."""
    data = json.loads(FIXTURE.read_text())
    data.update(over)
    return data


def _synthetic(**over) -> dict:
    """A hand-made result with the fixture's shape, for fields the fixture fixes."""
    data = _cli_json(usage=dict(USAGE), total_cost_usd=0.5,
                     modelUsage={"claude-opus-5-5": {}})
    data.update(over)
    return data


class FakeRunner:
    def __init__(self, stdout: str = "", returncode: int = 0, stderr: str = "",
                 raises: Exception | None = None) -> None:
        self.calls: list[dict] = []
        self._out = (stdout, returncode, stderr)
        self._raises = raises

    def __call__(self, cmd, *, input, env, timeout, cwd):
        self.calls.append({"cmd": cmd, "input": input, "env": env, "timeout": timeout,
                           "cwd": cwd})
        if self._raises:
            raise self._raises
        out, rc, err = self._out
        return subprocess.CompletedProcess(cmd, rc, out, err)


def _judge(runner: FakeRunner) -> dict:
    return judge.judge_unit(ClaudeCliClient(runner=runner), UNIT, "PROMPT")


def test_real_cli_fixture_maps_to_judge_record():
    runner = FakeRunner(FIXTURE.read_text())
    client = ClaudeCliClient(runner=runner)
    rec = judge.judge_unit(client, UNIT, "PROMPT")
    assert rec["verdict"] == "supported" and rec["unsupported_span"] is None
    assert rec["stop_reason"] == "end_turn"
    assert rec["usage"] == {"input_tokens": 2, "output_tokens": 261,
                            "cache_read_input_tokens": 0, "cache_creation_input_tokens": 3362}
    assert json.loads(rec["raw"]) == VERDICT
    assert client.total_cost_usd == Decimal("0.032124")
    assert client.observed_models == {"claude-opus-5-5"}


def test_fixture_has_no_session_identifiers():
    data = json.loads(FIXTURE.read_text())
    assert "session_id" not in data and "uuid" not in data


def test_structured_output_with_span_is_exact_schema_text():
    out = {"verdict": "partial", "unsupported_span": "5.5 billion"}
    rec = _judge(FakeRunner(json.dumps(_cli_json(structured_output=out))))
    assert (rec["verdict"], rec["unsupported_span"]) == ("partial", "5.5 billion")


def test_end_turn_stop_reason_with_structured_output_is_accepted():
    rec = _judge(FakeRunner(json.dumps(_cli_json(stop_reason="end_turn"))))
    assert rec["verdict"] == "supported"


def test_result_text_without_structured_output_raises():
    data = _cli_json()
    del data["structured_output"]
    with pytest.raises(RuntimeError, match="structured_output"):
        _judge(FakeRunner(json.dumps(data)))


def test_command_has_model_system_effort_schema_and_isolation_flags():
    runner = FakeRunner(json.dumps(_cli_json()))
    _judge(runner)
    call = runner.calls[0]
    cmd = call["cmd"]
    assert cmd[:2] == ["claude", "-p"]
    assert cmd[cmd.index("--model") + 1] == "claude-opus-5-5"
    assert cmd[cmd.index("--system-prompt") + 1] == "PROMPT"
    assert cmd[cmd.index("--effort") + 1] == judge.EFFORT
    assert json.loads(cmd[cmd.index("--json-schema") + 1]) == judge.VERDICT_SCHEMA
    assert cmd[cmd.index("--output-format") + 1] == "json"
    for flag in ("--no-session-persistence", "--strict-mcp-config", "--disable-slash-commands",
                 "--safe-mode"):
        assert flag in cmd
    assert "--bare" not in cmd
    assert cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--setting-sources") + 1] == ""
    assert call["input"] == judge.user_message(UNIT)
    assert "PROMPT" not in call["input"]


def test_runs_in_an_empty_temporary_cwd_that_is_cleaned_up():
    runner = FakeRunner(json.dumps(_cli_json()))
    seen = {}

    def spy(cmd, **kw):
        cwd = Path(kw["cwd"])
        seen["empty"] = cwd.is_dir() and not any(cwd.iterdir())
        seen["cwd"] = cwd
        return runner(cmd, **kw)

    judge.judge_unit(ClaudeCliClient(runner=spy), UNIT, "PROMPT")
    assert seen["empty"] and not seen["cwd"].exists()
    assert seen["cwd"] != Path.cwd()


def test_api_key_env_vars_stripped_and_others_untouched(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok-secret")
    monkeypatch.setenv("KEEP_ME", "yes")
    runner = FakeRunner(json.dumps(_cli_json()))
    _judge(runner)
    env = runner.calls[0]["env"]
    assert "ANTHROPIC_API_KEY" not in env and "ANTHROPIC_AUTH_TOKEN" not in env
    assert env["KEEP_ME"] == "yes"
    import os
    assert os.environ["ANTHROPIC_API_KEY"] == "sk-secret"  # parent env not mutated


def test_refusal_gives_refusal_verdict_even_when_is_error_true():
    data = _cli_json(stop_reason="refusal", is_error=True, subtype="error_during_execution")
    del data["structured_output"]
    assert _judge(FakeRunner(json.dumps(data)))["verdict"] == "refusal"


def test_refusal_without_usage_raises():
    data = _cli_json(stop_reason="refusal")
    del data["usage"]
    with pytest.raises(RuntimeError, match="usage"):
        _judge(FakeRunner(json.dumps(data)))


@pytest.mark.parametrize("over, match", [
    ({"stop_reason": None}, "stop_reason"),
    ({"stop_reason": "max_tokens"}, "stop_reason"),
    ({"subtype": "error_max_turns"}, "subtype"),
    ({"terminal_reason": "max_turns"}, "terminal_reason"),
    ({"api_error_status": 429}, "api_error_status"),
    ({"modelUsage": {"claude-sonnet-5-5": {}}}, "model"),
    ({"modelUsage": {"claude-opus-5-5": {}, "claude-haiku-5": {}}}, "model"),
    ({"modelUsage": {}}, "model"),
])
def test_unaccepted_results_raise_instead_of_becoming_verdicts(over, match):
    with pytest.raises(RuntimeError, match=match):
        _judge(FakeRunner(json.dumps(_cli_json(**over))))


def test_structured_output_that_is_not_a_schema_verdict_raises():
    for bad in ({"verdict": "maybe", "unsupported_span": None}, {"verdict": "supported"},
                {"verdict": "supported", "unsupported_span": None, "extra": 1}):
        with pytest.raises(RuntimeError, match="schema"):
            _judge(FakeRunner(json.dumps(_cli_json(structured_output=bad))))


def test_cost_is_counted_even_when_the_result_is_rejected():
    client = ClaudeCliClient(runner=FakeRunner(json.dumps(_cli_json(api_error_status=429))))
    with pytest.raises(RuntimeError):
        judge.judge_unit(client, UNIT, "P")
    assert client.total_cost_usd == Decimal("0.032124")


def test_refusal_cost_is_counted_once():
    data = _cli_json(stop_reason="refusal")
    client = ClaudeCliClient(runner=FakeRunner(json.dumps(data)))
    judge.judge_unit(client, UNIT, "P")
    assert client.total_cost_usd == Decimal("0.032124")


def test_limit_message_is_shown_when_is_error_true_and_model_usage_empty():
    data = _cli_json(is_error=True, result="You've hit your session limit", modelUsage={})
    del data["usage"]
    with pytest.raises(RuntimeError, match="session limit"):
        _judge(FakeRunner(json.dumps(data)))


def test_nonzero_exit_with_json_stdout_includes_its_result_text():
    out = json.dumps({"is_error": True, "result": "Weekly limit reached"})
    with pytest.raises(RuntimeError, match="Weekly limit reached"):
        _judge(FakeRunner(out, returncode=1, stderr=""))


def test_nonzero_exit_with_plain_stdout_includes_its_tail():
    out = "A" * 2000 + "THE-END"
    with pytest.raises(RuntimeError, match="THE-END"):
        _judge(FakeRunner(out, returncode=1))


def test_limit_message_with_is_error_false_raises():
    data = _cli_json(result="You've hit your session limit", subtype="success")
    del data["structured_output"]
    data["terminal_reason"] = "blocking_limit"
    with pytest.raises(RuntimeError):
        _judge(FakeRunner(json.dumps(data)))


def test_is_error_raises_with_result_text():
    data = _cli_json(is_error=True, result="Credit balance too low")
    with pytest.raises(RuntimeError, match="Credit balance too low"):
        _judge(FakeRunner(json.dumps(data)))


def test_nonzero_exit_raises_with_stderr_and_stdout_excerpt():
    with pytest.raises(RuntimeError) as err:
        _judge(FakeRunner("stdout detail here", returncode=2, stderr="boom on stderr"))
    assert "boom on stderr" in str(err.value) and "stdout detail here" in str(err.value)


def test_timeout_raises_runtime_error():
    runner = FakeRunner(raises=subprocess.TimeoutExpired("claude", 5, stderr=b"slow"))
    with pytest.raises(RuntimeError, match="timed out"):
        _judge(runner)


def test_non_json_output_raises():
    with pytest.raises(RuntimeError, match="non-JSON"):
        _judge(FakeRunner("not json at all", stderr="warn"))


def test_missing_usage_raises_rather_than_recording_zero_cost():
    data = _cli_json()
    del data["usage"]
    with pytest.raises(RuntimeError, match="usage"):
        _judge(FakeRunner(json.dumps(data)))


def test_missing_total_cost_raises():
    data = _cli_json()
    del data["total_cost_usd"]
    with pytest.raises(RuntimeError, match="total_cost_usd"):
        _judge(FakeRunner(json.dumps(data)))


def test_missing_cache_fields_default_to_zero():
    data = _synthetic(usage={"input_tokens": 5, "output_tokens": 6})
    rec = _judge(FakeRunner(json.dumps(data)))
    assert rec["usage"] == {"input_tokens": 5, "output_tokens": 6,
                            "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}


def test_client_sums_cli_total_cost_across_calls():
    client = ClaudeCliClient(runner=FakeRunner(json.dumps(_cli_json())))
    judge.judge_unit(client, UNIT, "P")
    judge.judge_unit(client, UNIT, "P")
    assert client.total_cost_usd == Decimal("0.064248")


def test_run_writes_v2_records(tmp_path):
    prompt = tmp_path / "p.md"
    prompt.write_text("PROMPT")
    out = tmp_path / "out.jsonl"
    runner = FakeRunner(json.dumps(_cli_json()))
    summary = judge.run([UNIT], out, "lbl", Decimal("5"), client=ClaudeCliClient(runner=runner),
                        prompt_path=prompt)
    rec = json.loads(out.read_text())
    assert summary["called"] == 1
    assert rec["verdict"] == "supported" and rec["model"] == "claude-opus-5-5"
    assert "provider" not in rec


def _meta(tmp_path, **over):
    units = tmp_path / "units.jsonl"
    if not units.exists():
        units.write_text("x\n")
    kw = {"cli_version": "9.9.9 (Claude Code)", "git_commit": "abc", "dirty": True}
    kw.update(over)
    return judge_cli.write_meta(tmp_path / "run.jsonl", units, Path(judge.PROMPT_PATH), **kw)


def test_meta_entry_fields(tmp_path):
    meta = _meta(tmp_path)
    assert meta == tmp_path / "run.jsonl.meta.json"
    (entry,) = json.loads(meta.read_text())
    assert entry["route"] == "claude-cli-subscription"
    assert entry["requested_model"] == "claude-opus-5-5"
    assert entry["requested_effort"] == judge.EFFORT
    assert entry["cli_version"] == "9.9.9 (Claude Code)"
    assert entry["git_commit"] == "abc" and entry["git_dirty"] is True
    assert entry["prompt_sha256"] == judge.sha256_file(judge.PROMPT_PATH)
    assert entry["units_sha256"] == judge.sha256_file(tmp_path / "units.jsonl")
    assert entry["timestamp_utc"].endswith("Z")
    assert any("max_tokens" in d for d in entry["known_route_differences"])
    assert any("structured" in d.lower() for d in entry["known_route_differences"])
    text = " ".join(entry["known_route_differences"])
    assert "unidentified" in text and "1,400" in text
    assert "preamble" not in text and "measured" not in text
    assert entry["cli_executable"] is None


def test_meta_appends_one_entry_per_invocation(tmp_path):
    _meta(tmp_path)
    meta = _meta(tmp_path, git_commit="def")
    assert [e["git_commit"] for e in json.loads(meta.read_text())] == ["abc", "def"]


@pytest.mark.parametrize("over", [{"cli_version": "1.0.0"}])
def test_meta_refuses_resume_when_cli_version_changed(tmp_path, over):
    _meta(tmp_path)
    with pytest.raises(ValueError, match="cli_version"):
        _meta(tmp_path, **over)
    assert len(json.loads((tmp_path / "run.jsonl.meta.json").read_text())) == 1


def test_meta_refuses_resume_when_units_changed(tmp_path):
    _meta(tmp_path)
    (tmp_path / "units.jsonl").write_text("changed\n")
    with pytest.raises(ValueError, match="units_sha256"):
        _meta(tmp_path)


def test_meta_refuses_resume_when_route_differs(tmp_path):
    meta = _meta(tmp_path)
    entries = json.loads(meta.read_text())
    entries[-1]["route"] = "api"
    meta.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="route"):
        _meta(tmp_path)


def test_finish_meta_records_observed_models_and_list_price_total(tmp_path):
    meta = _meta(tmp_path)
    judge_cli.finish_meta(meta, observed_models={"claude-opus-5-5"},
                          list_price_equivalent_usd=Decimal("0.064248"), called=2)
    (entry,) = json.loads(meta.read_text())
    assert entry["observed_models"] == ["claude-opus-5-5"]
    assert entry["list_price_equivalent_usd"] == "0.064248"
    assert entry["called"] == 2


def test_meta_refuses_existing_nonempty_out_with_no_meta(tmp_path):
    (tmp_path / "run.jsonl").write_text('{"unit_id": "a"}\n')
    with pytest.raises(ValueError, match="no meta"):
        _meta(tmp_path)
    assert not (tmp_path / "run.jsonl.meta.json").exists()


def test_meta_allows_empty_existing_out(tmp_path):
    (tmp_path / "run.jsonl").write_text("")
    assert _meta(tmp_path).exists()


def test_meta_refuses_out_whose_meta_list_is_empty(tmp_path):
    (tmp_path / "run.jsonl").write_text('{"unit_id": "a"}\n')
    (tmp_path / "run.jsonl.meta.json").write_text("[]")
    with pytest.raises(ValueError, match="no meta"):
        _meta(tmp_path)


def test_meta_records_executable_as_version_directory_name_only(tmp_path):
    meta = _meta(tmp_path, cli_executable="2.1.321")
    assert json.loads(meta.read_text())[0]["cli_executable"] == "2.1.321"


def test_resolve_executable_follows_symlinks_once(tmp_path):
    real = tmp_path / "versions" / "2.1.321"
    real.parent.mkdir()
    real.write_text("#!/bin/sh\n")
    link = tmp_path / "claude"
    link.symlink_to(real)
    path = judge_cli.resolve_executable(which=lambda name: str(link))
    assert path == real.resolve()
    assert judge_cli.version_dir_name(path) == "2.1.321"


def test_resolve_executable_raises_when_claude_missing():
    with pytest.raises(RuntimeError, match="claude"):
        judge_cli.resolve_executable(which=lambda name: None)


def test_every_call_uses_the_resolved_executable_path(tmp_path):
    runner = FakeRunner(json.dumps(_cli_json()))
    client = ClaudeCliClient(executable=str(tmp_path / "2.1.321"), runner=runner)
    judge.judge_unit(client, UNIT, "P")
    judge.judge_unit(client, UNIT, "P")
    assert [c["cmd"][0] for c in runner.calls] == [str(tmp_path / "2.1.321")] * 2


def test_finish_meta_returns_cli_cost_summed_over_all_entries(tmp_path):
    meta = _meta(tmp_path)
    judge_cli.finish_meta(meta, observed_models={"m"}, list_price_equivalent_usd=Decimal("1.5"),
                          called=1)
    _meta(tmp_path, git_commit="def")
    total = judge_cli.finish_meta(meta, observed_models={"m"},
                                  list_price_equivalent_usd=Decimal("0.25"), called=1)
    assert total == Decimal("1.75")
