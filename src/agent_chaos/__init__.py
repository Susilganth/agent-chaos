"""agent-chaos: Chaos Monkey for AI Agent & MCP Tool Loops."""

from .faults import (
    Fault,
    FaultResult,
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
from .harness import ChaosHarness, HardenedHarness, NaiveHarness, ToolCallTrace
from .metrics import BenchmarkReport, ScenarioResult, format_markdown, summarize_report
from .scenarios import default_scenarios, run_benchmark

__all__ = [
    "BenchmarkReport",
    "ChaosHarness",
    "Fault",
    "FaultResult",
    "HardenedHarness",
    "MalformedOutputFault",
    "NaiveHarness",
    "OversizedOutputFault",
    "PromptInjectionFault",
    "RateLimit429Fault",
    "RawStackTraceFault",
    "ScenarioResult",
    "SecretLeakFault",
    "SilentRejectFault",
    "SystemExitFault",
    "TimeoutFault",
    "ToolCallTrace",
    "default_scenarios",
    "format_markdown",
    "run_benchmark",
    "summarize_report",
]
__version__ = "0.1.0"
