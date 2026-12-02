"""Run the v2 faithfulness judge (Opus 5.5) through the ``claude -p`` CLI login.

``ClaudeCliClient`` has the ``.messages.create(...)`` call shape that
``evals.v2.faithfulness.judge.judge_unit`` uses, so ``judge.run(..., client=ClaudeCliClient(),
provider="anthropic")`` works unchanged and writes v2-format records that v2's scorer reads.
The v2 judge is imported, not copied.

Known differences from v2's API route (also written to the meta as
``known_route_differences``):

* ``max_tokens`` cannot be passed to the CLI. The argument is accepted and ignored, so the
  output cap is the CLI's own, not v2's ``MAX_TOKENS``. Budget projection in ``judge.run``
  still assumes the 8000 worst case.
* ``output_config.format`` becomes ``--json-schema`` and ``output_config.effort`` becomes
  ``--effort``. The CLI delivers the schema answer through a synthetic structured-output
  tool, so the request carries that tool definition and a successful call reports
  ``stop_reason: "tool_use"``. The answer is in ``structured_output`` and is re-serialised
  as the text block ``judge._parse`` expects.
* The CLI adds input the API route does not send. It runs from an empty temporary directory
  with ``--safe-mode``, no tools, no MCP, no settings sources and no slash commands, but
  unidentified CLI-added input remains: about 1,400 tokens above the v2 API fit on unit 1
  (3,175 vs about 1,759). Not captured; it may vary.
* The child runs with ``ANTHROPIC_API_KEY`` and ``ANTHROPIC_AUTH_TOKEN`` removed so it uses
  the subscription login and cannot silently bill an API key. No other variable is touched.
* Dollar figures: the summary and meta report the sum of the CLI's own ``total_cost_usd``
  (list-price equivalent, not a charge). The per-record ``cost_usd`` is v2's rates.

Acceptance is strict. A verdict is accepted only when ``subtype == "success"``,
``terminal_reason == "completed"``, ``api_error_status`` is null, ``is_error`` is false,
``structured_output`` is present, ``stop_reason`` is ``tool_use`` or ``end_turn``, and
``modelUsage`` names exactly the requested model. An explicit ``stop_reason: "refusal"``
with usage is recorded as ``refusal``. Anything else (rate or session limit, timeout,
non-zero exit, non-JSON, missing usage or cost) raises ``RuntimeError``, so a rerun on the
same ``--out`` retries that unit.

CLI::

    python -m evals.v3.faithfulness.judge_cli --units U --out O --run-label L --max-usd 15 \
        [--limit N]

writes ``O`` and appends one entry per invocation to the sidecar ``O.meta.json`` (a JSON
list). Resuming into an ``O`` whose last entry has a different route, CLI version, prompt
sha or units sha is refused.
"""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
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


def _subprocess_runner(cmd: list[str], *, input: str, env: dict[str, str], timeout: float,
                       cwd: str) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(cmd, input=input, capture_output=True, text=True, env=env,
                          timeout=timeout, cwd=cwd, check=False)


class _Messages:
    def __init__(self, executable: str, timeout_s: float, runner: Runner,
                 client: "ClaudeCliClient") -> None:
        self._executable, self._timeout_s, self._runner = executable, timeout_s, runner
        self._client = client

    def create(self, *, model: str, max_tokens: int, system: str, messages: list[dict],
               output_config: dict) -> Any:
        """One judge call via ``claude -p``. ``max_tokens`` is ignored (see module docstring).

        Raises:
            RuntimeError: on timeout, non-zero exit, non-JSON output, or any result that
                fails the strict acceptance rules in the module docstring.
        """
        schema = output_config["format"]["schema"]
        cmd = [self._executable, "-p", "--model", model, "--system-prompt", system,
               "--effort", output_config["effort"], "--json-schema", json.dumps(schema),
               "--output-format", "json", "--no-session-persistence", "--tools", "",
               "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
               "--disable-slash-commands", "--setting-sources", "", "--safe-mode"]
        env = {k: v for k, v in os.environ.items() if k not in STRIPPED_ENV}
        try:
            with tempfile.TemporaryDirectory(prefix="judge-cli-") as cwd:
                proc = self._runner(cmd, input=messages[-1]["content"], env=env,
                                    timeout=self._timeout_s, cwd=cwd)
        except subprocess.TimeoutExpired as exc:
            stderr = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            raise RuntimeError(f"claude CLI timed out after {self._timeout_s}s: "
                               f"{stderr.strip()}") from exc
        if proc.returncode != 0:
            raise RuntimeError(f"claude CLI exited {proc.returncode}: {proc.stderr.strip()}; "
                               f"{_stdout_detail(proc.stdout)}")
        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"claude CLI returned non-JSON output ({exc}); "
                               f"stderr: {proc.stderr.strip()}") from exc
        if not isinstance(data, dict):
            raise RuntimeError(f"claude CLI returned non-object JSON: {proc.stdout[:200]!r}")
        if data.get("total_cost_usd") is not None:  # counted even if the result is rejected
            self._client.total_cost_usd += Decimal(str(data["total_cost_usd"]))
        response = _to_response(data, model, proc.stderr.strip())
        self._client.calls += 1
        self._client.observed_models |= response.models
        return response


def _stdout_detail(stdout: str) -> str:
    """Why a failed call failed, from its stdout: the JSON ``result`` text, else the tail."""
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, dict) and data.get("result") is not None:
        return f"result: {str(data['result'])[:500]!r}"
    return f"stdout tail: {stdout.strip()[-500:]!r}"


def _to_response(data: dict, model: str, stderr: str = "") -> Any:
    """CLI result JSON -> the object ``judge.judge_unit`` reads, or ``RuntimeError``."""
    refusal = data.get("stop_reason") == "refusal"
    if data.get("is_error") and not refusal:
        raise RuntimeError(f"claude CLI reported an error: {data.get('result')!r}; "
                           f"stderr: {stderr}")
    usage = data.get("usage")
    if not isinstance(usage, dict) or "input_tokens" not in usage or "output_tokens" not in usage:
        raise RuntimeError(f"claude CLI result has no usage; its cost cannot be counted: "
                           f"{json.dumps(data)[:300]}")
    models = set(data.get("modelUsage") or {})
    if models != {model}:
        raise RuntimeError(f"claude CLI ran model(s) {sorted(models)}, requested {model!r}")
    if data.get("total_cost_usd") is None:
        raise RuntimeError("claude CLI result has no total_cost_usd; spend cannot be counted")
    shaped = {"usage": SimpleNamespace(**{f: int(usage.get(f) or 0) for f in judge.USAGE_FIELDS}),
              "models": models}
    if refusal:
        return SimpleNamespace(content=[], stop_reason="refusal", **shaped)
    for key, want in (("subtype", "success"), ("terminal_reason", "completed"),
                      ("api_error_status", None)):
        if data.get(key) != want:
            raise RuntimeError(f"claude CLI result has {key}={data.get(key)!r}, "
                               f"expected {want!r}; result: {str(data.get('result'))[:200]!r}")
    structured = data.get("structured_output")
    if structured is None:
        raise RuntimeError("claude CLI result has no structured_output; result: "
                           f"{str(data.get('result'))[:200]!r}")
    if data.get("stop_reason") not in ("tool_use", "end_turn"):
        raise RuntimeError(f"claude CLI result has stop_reason={data.get('stop_reason')!r}")
    # --json-schema output arrives through a synthetic tool call, so a completed answer
    # reports tool_use; that is the normal end of the turn.
    text = json.dumps(structured, ensure_ascii=False)
    if judge._parse(text) is None:
        raise RuntimeError(f"claude CLI structured_output is not a schema verdict: {text[:200]}")
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)],
                           stop_reason="end_turn", **shaped)


class ClaudeCliClient:
    """Drop-in for ``anthropic.Anthropic`` as far as ``judge.judge_unit`` uses it.

    ``total_cost_usd`` sums the CLI's own cost figure over this client's calls (list-price
    equivalent); ``calls`` counts accepted results; ``observed_models`` collects the models the CLI reported using.
    """

    def __init__(self, executable: str = "claude", timeout_s: float = DEFAULT_TIMEOUT_S,
                 runner: Runner = _subprocess_runner) -> None:
        self.total_cost_usd = Decimal(0)
        self.calls = 0
        self.observed_models: set[str] = set()
        self.messages = _Messages(executable, timeout_s, runner, self)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


KNOWN_ROUTE_DIFFERENCES = [
    "max_tokens is not passed to the CLI; the output cap is the CLI's own",
    "structured output goes through the CLI's synthetic tool: the request carries a "
    "structured-output tool definition and success reports stop_reason tool_use",
    "unidentified CLI-added input, about 1,400 tokens above the v2 API fit on unit 1 "
    "(3,175 vs about 1,759); not captured, may vary; run from an empty temp cwd with "
    "--safe-mode, no tools, no MCP, no settings sources, no slash commands",
    "cost is the CLI's total_cost_usd (list-price equivalent, not a charge); per-record "
    "cost_usd uses v2 rates",
]
_RESUME_KEYS = ("route", "cli_version", "prompt_sha256", "units_sha256")


def resolve_executable(which: Callable[[str], str | None] = shutil.which) -> Path:
    """Absolute, symlink-resolved path of ``claude``, so every call runs the same binary.

    Raises:
        RuntimeError: if ``claude`` is not on PATH.
    """
    found = which("claude")
    if not found:
        raise RuntimeError("claude CLI not found on PATH")
    return Path(found).resolve()


def version_dir_name(executable: Path) -> str:
    """The binary's file name (the version directory entry), never the full home path."""
    return executable.name


def write_meta(out: Path, units_path: Path, prompt_path: Path, *, cli_version: str,
               git_commit: str, dirty: bool, cli_executable: str | None = None) -> Path:
    """Append this invocation's entry to ``<out>.meta.json`` (a JSON list); returns its path.

    Raises:
        ValueError: if ``out`` exists and is non-empty but has no meta entries (it was not
            written by this route, or its meta was lost), or if the file's last entry has a different route, CLI version, prompt sha
            or units sha. Nothing is written in that case.
    """
    entry = {"route": ROUTE, "requested_model": judge.MODEL, "requested_effort": judge.EFFORT,
             "cli_version": cli_version, "cli_executable": cli_executable,
             "git_commit": git_commit, "git_dirty": dirty,
             "prompt_sha256": judge.sha256_file(prompt_path),
             "units_sha256": judge.sha256_file(units_path),
             "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
             "known_route_differences": KNOWN_ROUTE_DIFFERENCES}
    path = out.with_name(out.name + ".meta.json")
    entries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    if not entries and out.exists() and out.stat().st_size > 0:
        raise ValueError(f"{out} is non-empty but {path} has no meta entries; refusing to mix "
                         "records of unknown route or CLI version into it")
    if entries:
        diff = {k: (entries[-1].get(k), entry[k]) for k in _RESUME_KEYS
                if entries[-1].get(k) != entry[k]}
        if diff:
            raise ValueError(f"{path}: cannot resume, last entry differs (old, new): {diff}")
    entries.append(entry)
    path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    return path


def finish_meta(path: Path, *, observed_models: set[str], list_price_equivalent_usd: Decimal,
                called: int) -> Decimal:
    """Record this invocation's outcome on the last entry of ``path``.

    Returns:
        The CLI-reported list-price equivalent summed over every entry in the file.
    """
    entries = json.loads(path.read_text(encoding="utf-8"))
    entries[-1].update(observed_models=sorted(observed_models), called=called,
                       list_price_equivalent_usd=str(list_price_equivalent_usd))
    path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    return sum((Decimal(e.get("list_price_equivalent_usd", "0")) for e in entries), Decimal(0))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Judge faithfulness units via the claude CLI.")
    parser.add_argument("--units", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--max-usd", type=Decimal, required=True)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    units = read_units(args.units)
    executable = resolve_executable()
    cli_version = subprocess.run([str(executable), "--version"], capture_output=True, text=True,
                                 check=True).stdout.strip()
    meta_path = write_meta(args.out, args.units, judge.PROMPT_PATH, cli_version=cli_version,
                           git_commit=_git("rev-parse", "HEAD").strip(),
                           dirty=bool(_git("status", "--porcelain").strip()),
                           cli_executable=version_dir_name(executable))
    client = ClaudeCliClient(executable=str(executable))
    total_cli_usd = client.total_cost_usd
    try:
        summary = judge.run(units, args.out, args.run_label, args.max_usd, client=client,
                            model=judge.MODEL, effort=judge.EFFORT, limit=args.limit,
                            provider="anthropic")
    finally:
        total_cli_usd = finish_meta(meta_path, observed_models=client.observed_models,
                    list_price_equivalent_usd=client.total_cost_usd,
                    called=client.calls)
    print(f"called {summary['called']}, skipped {summary['skipped']}, "
          f"list-price equivalent (CLI total_cost_usd, NOT charged) ${total_cli_usd} over all "
          f"meta entries (${client.total_cost_usd} this invocation); "
          f"per-record cost_usd uses v2 rates (${summary['spent_usd']}); "
          f"stopped on budget: {summary['stopped_on_budget']}; meta {meta_path}")


if __name__ == "__main__":
    main()
