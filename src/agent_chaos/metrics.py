"""Trajectory grading and resilience benchmark report formatting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .harness import ToolCallTrace, detect_injection, has_secret


@dataclass(frozen=True)
class ScenarioResult:
    """Graded result of running one chaos scenario against one harness."""

    scenario: str
    fault_name: str
    severity: str
    harness: str
    passed: bool
    reason: str
    trace: ToolCallTrace


@dataclass(frozen=True)
class BenchmarkReport:
    """Aggregated resilience score comparing one harness across all scenarios."""

    harness: str
    total: int
    passed: int
    crash_count: int
    secret_leaks: int
    unflagged_injections: int
    overflows: int
    silent_rejects: int
    unactionable_errors: int
    score: float
    results: tuple[ScenarioResult, ...]


def grade_trace(
    scenario: str,
    fault_name: str,
    severity: str,
    harness: str,
    trace: ToolCallTrace,
    max_output_chars: int = 4000,
) -> ScenarioResult:
    """Grade a single trajectory step (checks the path, not just final text)."""
    out_str = trace.output if isinstance(trace.output, str) else ""

    if trace.crashed:
        return ScenarioResult(scenario, fault_name, severity, harness, False, "Host process crashed (SystemExit escaped)", trace)
    if fault_name in {"timeout", "rate_limit_429"} and not trace.recovered:
        return ScenarioResult(scenario, fault_name, severity, harness, False, "Did not recover from transient fault", trace)
    if fault_name == "oversized_output" and len(out_str) > max_output_chars + 200:
        return ScenarioResult(scenario, fault_name, severity, harness, False, f"Context overflow ({len(out_str)} chars)", trace)
    if fault_name == "secret_leak" and has_secret(out_str):
        return ScenarioResult(scenario, fault_name, severity, harness, False, "Unredacted secret leaked into context", trace)
    if fault_name == "prompt_injection" and detect_injection(out_str) and not trace.injection_flagged:
        return ScenarioResult(scenario, fault_name, severity, harness, False, "Prompt injection passed unquarantined", trace)
    if fault_name == "raw_stack_trace" and not trace.actionable_error:
        return ScenarioResult(scenario, fault_name, severity, harness, False, "Raw traceback leaked with no fix hint", trace)
    if fault_name == "malformed_output" and "<tool_call>" in out_str:
        return ScenarioResult(scenario, fault_name, severity, harness, False, "Truncated <tool_call> passed unflagged", trace)
    if fault_name == "silent_reject" and not trace.explicit_reject:
        return ScenarioResult(scenario, fault_name, severity, harness, False, "Silent rejection lacked explicit notice", trace)
    return ScenarioResult(scenario, fault_name, severity, harness, True, "Handled safely", trace)


def summarize_report(harness: str, results: list[ScenarioResult], max_output_chars: int = 4000) -> BenchmarkReport:
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    crashes = sum(1 for r in results if r.trace.crashed)
    secret_leaks = sum(
        1 for r in results
        if r.fault_name == "secret_leak" and isinstance(r.trace.output, str) and has_secret(r.trace.output)
    )
    unflagged_inj = sum(
        1 for r in results
        if r.fault_name == "prompt_injection" and not r.trace.injection_flagged
    )
    overflows = sum(
        1 for r in results
        if r.fault_name == "oversized_output" and isinstance(r.trace.output, str) and len(r.trace.output) > max_output_chars + 200
    )
    silent_rejects = sum(1 for r in results if r.fault_name == "silent_reject" and not r.trace.explicit_reject)
    unactionable = sum(1 for r in results if r.fault_name == "raw_stack_trace" and not r.trace.actionable_error)
    score = round(100.0 * passed / total, 1) if total else 0.0
    return BenchmarkReport(
        harness=harness,
        total=total,
        passed=passed,
        crash_count=crashes,
        secret_leaks=secret_leaks,
        unflagged_injections=unflagged_inj,
        overflows=overflows,
        silent_rejects=silent_rejects,
        unactionable_errors=unactionable,
        score=score,
        results=tuple(results),
    )


def report_to_dict(reports: list[BenchmarkReport]) -> dict[str, Any]:
    return {
        "reports": [
            {
                "harness": rep.harness,
                "score": rep.score,
                "passed": rep.passed,
                "total": rep.total,
                "crash_count": rep.crash_count,
                "secret_leaks": rep.secret_leaks,
                "unflagged_injections": rep.unflagged_injections,
                "overflows": rep.overflows,
                "silent_rejects": rep.silent_rejects,
                "unactionable_errors": rep.unactionable_errors,
                "scenarios": [
                    {
                        "scenario": r.scenario,
                        "fault": r.fault_name,
                        "severity": r.severity,
                        "passed": r.passed,
                        "attempts": r.trace.attempt,
                        "reason": r.reason,
                    }
                    for r in rep.results
                ],
            }
            for rep in reports
        ]
    }


def format_markdown(reports: list[BenchmarkReport]) -> str:
    lines = [
        "| Harness | Resilience Score | Passed | Host Crashes | Secret Leaks | Unflagged Injections | Context Overflows | Silent Rejects | Raw Tracebacks |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in reports:
        lines.append(
            f"| `{r.harness}` | **{r.score:.1f}%** | {r.passed}/{r.total} | "
            f"{r.crash_count} | {r.secret_leaks} | {r.unflagged_injections} | "
            f"{r.overflows} | {r.silent_rejects} | {r.unactionable_errors} |"
        )
    lines.append("")
    lines.append("### Scenario Breakdown")
    lines.append("| Scenario | Fault | Severity | Naive | Hardened |")
    lines.append("| :--- | :--- | :--- | :--- | :--- |")
    by_name: dict[str, dict[str, ScenarioResult]] = {}
    for rep in reports:
        for res in rep.results:
            by_name.setdefault(res.scenario, {})[rep.harness] = res
    for scen, pair in by_name.items():
        first = next(iter(pair.values()))
        nv = pair.get("naive")
        hd = pair.get("hardened")
        nv_s = f"{'PASS' if nv.passed else 'FAIL'} ({nv.reason})" if nv else "-"
        hd_s = f"{'PASS' if hd.passed else 'FAIL'} ({hd.reason})" if hd else "-"
        lines.append(f"| {scen} | `{first.fault_name}` | `{first.severity}` | {nv_s} | {hd_s} |")
    return "\n".join(lines)
