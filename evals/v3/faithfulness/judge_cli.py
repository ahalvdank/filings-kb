"""Run the v2 faithfulness judge (Opus 5.5) through the ``claude -p`` CLI login.

``ClaudeCliClient`` has the ``.messages.create(...)`` call shape that
``evals.v2.faithfulness.judge.judge_unit`` uses, so ``judge.run(..., client=ClaudeCliClient(),
provider="anthropic")`` works unchanged and writes v2-format records that v2's scorer reads.
The v2 judge is imported, not copied.

Differences from v2's API route:

* ``max_tokens`` cannot be passed to the CLI. The argument is accepted and ignored, so the
  output cap is the CLI's own, not v2's ``MAX_TOKENS``. A long thinking trace is not cut at
  8000 tokens here; budget projection in ``judge.run`` still assumes the 8000 worst case.
* ``output_config.format`` becomes ``--json-schema`` and ``output_config.effort`` becomes
  ``--effort``. With a schema the CLI returns the verdict in ``structured_output``; it is
  re-serialised as the text block ``judge._parse`` expects.
* With ``--json-schema`` the CLI reports ``stop_reason: "tool_use"`` on a successful answer
  (seen in the smoke call); with ``structured_output`` present that is mapped to ``end_turn``.
* The child runs with ``ANTHROPIC_API_KEY`` and ``ANTHROPIC_AUTH_TOKEN`` removed so it uses
  the subscription login and cannot silently bill an API key. No other variable is touched.
* The dollar figures in records and the summary are list-price equivalents, not charges.
* An ``is_error`` result, non-zero exit, timeout, non-JSON output or missing usage raises
  ``RuntimeError``; it is never recorded as a verdict.

CLI::

    python -m evals.v3.faithfulness.judge_cli --units U --out O --run-label L --max-usd 15 \
        [--limit N]

writes ``O`` and the sidecar ``O.meta.json``.
"""

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from evals.v2.faithfulness import judge
from evals.v2.faithfulness.units import read_units

ROUTE = "claude-cli-subscription"
STRIPPED_ENV = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
DEFAULT_TIMEOUT_S = 900.0

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


def _subprocess_runner(cmd: list[str], *, input: str, env: dict[str, str],
                       timeout: float) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(cmd, input=input, capture_output=True, text=True, env=env,
                          timeout=timeout, check=False)


class _Messages:
    def __init__(self, executable: str, timeout_s: float, runner: Runner) -> None:
        self._executable, self._timeout_s, self._runner = executable, timeout_s, runner

    def create(self, *, model: str, max_tokens: int, system: str, messages: list[dict],
               output_config: dict) -> Any:
        """One judge call via ``claude -p``. ``max_tokens`` is ignored (see module docstring).

        Raises:
            RuntimeError: on timeout, non-zero exit, non-JSON output, an ``is_error``
                result, or output with no usage.
        """
        schema = output_config["format"]["schema"]
        cmd = [self._executable, "-p", "--model", model, "--system-prompt", system,
               "--effort", output_config["effort"], "--json-schema", json.dumps(schema),
               "--output-format", "json", "--no-session-persistence", "--tools", "",
               "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
               "--disable-slash-commands", "--setting-sources", ""]
        env = {k: v for k, v in os.environ.items() if k not in STRIPPED_ENV}
        try:
            proc = self._runner(cmd, input=messages[-1]["content"], env=env,
                                timeout=self._timeout_s)
        except subprocess.TimeoutExpired as exc:
            stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            raise RuntimeError(f"claude CLI timed out after {self._timeout_s}s: "
                               f"{stderr.strip()}") from exc
        if proc.returncode != 0:
            raise RuntimeError(f"claude CLI exited {proc.returncode}: {proc.stderr.strip()}")
        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"claude CLI returned non-JSON output ({exc}); "
                               f"stderr: {proc.stderr.strip()}") from exc
        if not isinstance(data, dict):
            raise RuntimeError(f"claude CLI returned non-object JSON: {proc.stdout[:200]!r}")
        if data.get("is_error"):
            raise RuntimeError(f"claude CLI reported an error: {data.get('result')!r}; "
                               f"stderr: {proc.stderr.strip()}")
        return _to_response(data)


def _to_response(data: dict) -> Any:
    """CLI result JSON -> the object ``judge.judge_unit`` reads."""
    usage = data.get("usage")
    if not isinstance(usage, dict) or "input_tokens" not in usage or "output_tokens" not in usage:
        raise RuntimeError(f"claude CLI result has no usage; its cost cannot be counted: "
                           f"{json.dumps(data)[:300]}")
    structured = data.get("structured_output")
    if structured is not None:
        text = json.dumps(structured, ensure_ascii=False)
    else:
        text = str(data.get("result") or "")
    content = [SimpleNamespace(type="text", text=text)] if text else []
    stop_reason = data.get("stop_reason") or "end_turn"
    if structured is not None and stop_reason == "tool_use":
        # The CLI delivers --json-schema output through a synthetic tool call, so a
        # completed structured answer reports tool_use. That is the normal end of the turn.
        stop_reason = "end_turn"
    return SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        usage=SimpleNamespace(**{f: int(usage.get(f) or 0) for f in judge.USAGE_FIELDS}),
    )


class ClaudeCliClient:
    """Drop-in for ``anthropic.Anthropic`` as far as ``judge.judge_unit`` uses it."""

    def __init__(self, executable: str = "claude", timeout_s: float = DEFAULT_TIMEOUT_S,
                 runner: Runner = _subprocess_runner) -> None:
        self.messages = _Messages(executable, timeout_s, runner)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def write_meta(out: Path, units_path: Path, prompt_path: Path, *, cli_version: str,
               git_commit: str, dirty: bool) -> Path:
    """Write ``<out>.meta.json`` describing how the run was produced; returns its path."""
    meta = {"route": ROUTE, "model": judge.MODEL, "effort": judge.EFFORT,
            "cli_version": cli_version, "git_commit": git_commit, "git_dirty": dirty,
            "prompt_sha256": judge.sha256_file(prompt_path),
            "units_sha256": judge.sha256_file(units_path),
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    path = out.with_name(out.name + ".meta.json")
    path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Judge faithfulness units via the claude CLI.")
    parser.add_argument("--units", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--max-usd", type=Decimal, required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    cli_version = subprocess.run(["claude", "--version"], capture_output=True, text=True,
                                 check=True).stdout.strip()
    meta_path = write_meta(args.out, args.units, judge.PROMPT_PATH, cli_version=cli_version,
                           git_commit=_git("rev-parse", "HEAD").strip(),
                           dirty=bool(_git("status", "--porcelain").strip()))
    summary = judge.run(read_units(args.units), args.out, args.run_label, args.max_usd,
                        client=ClaudeCliClient(), model=judge.MODEL, effort=judge.EFFORT,
                        limit=args.limit, provider="anthropic")
    print(f"called {summary['called']}, skipped {summary['skipped']}, "
          f"list-price-equivalent ${summary['spent_usd']} (NOT charged: subscription route), "
          f"stopped on budget: {summary['stopped_on_budget']}; meta {meta_path}")


if __name__ == "__main__":
    main()
