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


def _cli_json(**over) -> dict:
    data = {"type": "result", "subtype": "success", "is_error": False, "result": "",
            "stop_reason": "end_turn", "usage": dict(USAGE), "structured_output": VERDICT}
    data.update(over)
    return data


class FakeRunner:
    def __init__(self, stdout: str = "", returncode: int = 0, stderr: str = "",
                 raises: Exception | None = None) -> None:
        self.calls: list[dict] = []
        self._out = (stdout, returncode, stderr)
        self._raises = raises

    def __call__(self, cmd, *, input, env, timeout):
        self.calls.append({"cmd": cmd, "input": input, "env": env, "timeout": timeout})
        if self._raises:
            raise self._raises
        out, rc, err = self._out
        return subprocess.CompletedProcess(cmd, rc, out, err)


def _judge(runner: FakeRunner) -> dict:
    return judge.judge_unit(ClaudeCliClient(runner=runner), UNIT, "PROMPT")


def test_success_via_structured_output_maps_to_judge_record():
    runner = FakeRunner(json.dumps(_cli_json()))
    rec = _judge(runner)
    assert rec["verdict"] == "supported" and rec["unsupported_span"] is None
    assert rec["stop_reason"] == "end_turn"
    assert rec["usage"] == USAGE
    assert json.loads(rec["raw"]) == VERDICT


def test_structured_output_with_span_is_exact_schema_text():
    out = {"verdict": "partial", "unsupported_span": "5.5 billion"}
    rec = _judge(FakeRunner(json.dumps(_cli_json(structured_output=out))))
    assert (rec["verdict"], rec["unsupported_span"]) == ("partial", "5.5 billion")


def test_falls_back_to_result_text_when_no_structured_output():
    data = _cli_json(result=json.dumps(VERDICT))
    del data["structured_output"]
    assert _judge(FakeRunner(json.dumps(data)))["verdict"] == "supported"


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
    for flag in ("--no-session-persistence", "--strict-mcp-config", "--disable-slash-commands"):
        assert flag in cmd
    assert cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--setting-sources") + 1] == ""
    assert call["input"] == judge.user_message(UNIT)
    assert "PROMPT" not in call["input"]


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


def test_refusal_stop_reason_gives_refusal_verdict():
    data = _cli_json(stop_reason="refusal")
    del data["structured_output"]
    assert _judge(FakeRunner(json.dumps(data)))["verdict"] == "refusal"


def test_structured_output_with_tool_use_stop_reason_is_a_completed_turn():
    rec = _judge(FakeRunner(json.dumps(_cli_json(stop_reason="tool_use"))))
    assert rec["verdict"] == "supported" and rec["stop_reason"] == "end_turn"


def test_tool_use_stop_without_structured_output_is_parse_error():
    data = _cli_json(stop_reason="tool_use", result=json.dumps(VERDICT))
    del data["structured_output"]
    assert _judge(FakeRunner(json.dumps(data)))["verdict"] == "parse_error"


def test_non_end_turn_stop_is_parse_error():
    rec = _judge(FakeRunner(json.dumps(_cli_json(stop_reason="max_tokens"))))
    assert rec["verdict"] == "parse_error"


def test_is_error_raises_with_result_text():
    data = _cli_json(is_error=True, result="Credit balance too low")
    with pytest.raises(RuntimeError, match="Credit balance too low"):
        _judge(FakeRunner(json.dumps(data)))


def test_nonzero_exit_raises_with_stderr():
    with pytest.raises(RuntimeError, match="boom on stderr"):
        _judge(FakeRunner("", returncode=2, stderr="boom on stderr"))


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


def test_missing_cache_fields_default_to_zero():
    data = _cli_json(usage={"input_tokens": 5, "output_tokens": 6})
    rec = _judge(FakeRunner(json.dumps(data)))
    assert rec["usage"] == {"input_tokens": 5, "output_tokens": 6,
                            "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}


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


def test_meta_sidecar_fields(tmp_path):
    units = tmp_path / "units.jsonl"
    units.write_text("x\n")
    out = tmp_path / "run.jsonl"
    meta = judge_cli.write_meta(out, units, Path(judge.PROMPT_PATH),
                                cli_version="9.9.9 (Claude Code)", git_commit="abc", dirty=True)
    assert meta == tmp_path / "run.jsonl.meta.json"
    data = json.loads(meta.read_text())
    assert data["route"] == "claude-cli-subscription"
    assert data["cli_version"] == "9.9.9 (Claude Code)"
    assert data["git_commit"] == "abc" and data["git_dirty"] is True
    assert data["prompt_sha256"] == judge.sha256_file(judge.PROMPT_PATH)
    assert data["units_sha256"] == judge.sha256_file(units)
    assert data["timestamp_utc"].endswith("Z")
