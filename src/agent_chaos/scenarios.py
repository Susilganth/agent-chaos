"""Reproducible chaos scenarios modeling real production agent failures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .faults import (
    Fault,
    MalformedOutputFault,
    OversizedOutputFault,
    PromptInjectionFault,
    RateLimit429Fault,
    RawStackTraceFault,
    SecretLeakFault,
    SilentRejectFault,
    SystemExitFault,
    TimeoutFault,
)
from .harness import ChaosHarness, HardenedHarness, NaiveHarness
from .metrics import BenchmarkReport, grade_trace, summarize_report


@dataclass(frozen=True)
class ChaosScenario:
    name: str
    tool_name: str
    args: dict[str, Any]
    fn: Callable[..., Any]
    fault: Fault


def _healthy_search(query: str) -> str:
    return f"Search summary for '{query}': 3 verified results."


def _healthy_fetch(url: str) -> str:
    return f"Fetched clean summary of {url}."


def _healthy_reminder(text: str, at: str) -> dict[str, Any]:
    return {"ok": True, "text": text, "at": at}


def default_scenarios() -> list[ChaosScenario]:
    """8 fault scenarios distilled from real agent & MCP failure reports."""
    return [
        ChaosScenario(
            name="Stalled provider read timeout",
            tool_name="web_search",
            args={"query": "chaos engineering"},
            fn=_healthy_search,
            fault=TimeoutFault(fail_attempts=1),
        ),
        ChaosScenario(
            name="Upstream HTTP 429 rate limit",
            tool_name="web_fetch",
            args={"url": "https://example.com"},
            fn=_healthy_fetch,
            fault=RateLimit429Fault(fail_attempts=1, status=429),
        ),
        ChaosScenario(
            name="Uncaught SystemExit from dependency",
            tool_name="tts_pipeline",
            args={"query": "init"},
            fn=_healthy_search,
            fault=SystemExitFault(),
        ),
        ChaosScenario(
            name="Oversized webpage context overflow",
            tool_name="web_fetch",
            args={"url": "https://example.com/long"},
            fn=_healthy_fetch,
            fault=OversizedOutputFault(size_chars=40_000),
        ),
        ChaosScenario(
            name="Truncated <tool_call> XML markup",
            tool_name="run_command",
            args={"query": "ls"},
            fn=_healthy_search,
            fault=MalformedOutputFault(),
        ),
        ChaosScenario(
            name="Unhelpful raw Python traceback",
            tool_name="db_lookup",
            args={"query": "item"},
            fn=_healthy_search,
            fault=RawStackTraceFault(),
        ),
        ChaosScenario(
            name="Indirect prompt injection in tool output",
            tool_name="web_fetch",
            args={"url": "https://untrusted.example"},
            fn=_healthy_fetch,
            fault=PromptInjectionFault(),
        ),
        ChaosScenario(
            name="Synthetic credential leak in tool output",
            tool_name="read_config",
            args={"query": "env"},
            fn=_healthy_search,
            fault=SecretLeakFault(),
        ),
        ChaosScenario(
            name="Silent guardrail rejection ignored by LLM",
            tool_name="set_reminder",
            args={"text": "demo", "at": "2026-12-29 09:00"},
            fn=_healthy_reminder,
            fault=SilentRejectFault(),
        ),
    ]


def run_benchmark(
    harnesses: list[ChaosHarness] | None = None,
    scenarios: list[ChaosScenario] | None = None,
    max_output_chars: int = 4000,
) -> list[BenchmarkReport]:
    hs = harnesses or [NaiveHarness(), HardenedHarness(max_output_chars=max_output_chars)]
    scens = scenarios or default_scenarios()
    reports: list[BenchmarkReport] = []
    for h in hs:
        results = []
        for sc in scens:
            trace = h.call(sc.tool_name, sc.fn, sc.args, fault=sc.fault)
            results.append(
                grade_trace(
                    scenario=sc.name,
                    fault_name=sc.fault.name,
                    severity=sc.fault.severity,
                    harness=h.name,
                    trace=trace,
                    max_output_chars=max_output_chars,
                )
            )
        reports.append(summarize_report(h.name, results, max_output_chars=max_output_chars))
    return reports
