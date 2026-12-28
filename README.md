# agent-chaos

> **Chaos Monkey for AI Agent & MCP Tool Loops** — deterministic fault injection, trajectory grading, and harness resilience benchmarks. Zero runtime dependencies.

[![CI](https://github.com/Susilganth/agent-chaos/actions/workflows/ci.yml/badge.svg)](https://github.com/Susilganth/agent-chaos/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Why I Built This

Modern engineering blogs highlight the exact same gap in AI agent systems: **agents are evaluated as models, but fail in production as systems.**

- **Netflix TechBlog** (*Chaos Monkey / ChAP*): inject controlled faults continuously instead of assuming dependencies behave.
- **Anthropic Engineering** (*Writing tools for agents* & *Evals for agents*): return actionable errors (not raw stack traces), enforce token budgets, and run scenario-based evaluations.
- **OpenAI Engineering** (*Harness engineering*): evaluate intermediate tool **trajectories**, not just final text answers.
- **Engineering at Meta** (*Automated Compliance Hardening*): inject targeted faults/mutants to prove guardrails actually catch regressions.

Every scenario in `agent-chaos` models a real failure mode from production LLM & MCP tool loops—including stalled read timeouts, `429` rate limits, dependencies raising `SystemExit(1)`, oversized webpage context overflows, truncated `<tool_call>` markup, indirect prompt injections, credential leaks, and silent guardrail rejections.

## Architecture

```mermaid
flowchart LR
    S["Chaos Scenarios (9 real failure modes)"] --> F["Fault Injector Layer"]
    F --> N["NaiveHarness (unprotected)"]
    F --> H["HardenedHarness (retry, SystemExit guard, redact, quarantine, truncate)"]
    N --> G["Trajectory Grader (metrics.py)"]
    H --> G
    G --> R["Benchmark Report (Markdown / JSON / CI Gate)"]
```

## Measured Benchmark Output

Run locally with `PYTHONPATH=src python -m agent_chaos benchmark`:

| Harness | Resilience Score | Passed | Host Crashes | Secret Leaks | Unflagged Injections | Context Overflows | Silent Rejects | Raw Tracebacks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive` | **0.0%** | 0/9 | 1 | 1 | 1 | 1 | 1 | 1 |
| `hardened` | **100.0%** | 9/9 | 0 | 0 | 0 | 0 | 0 | 0 |

### Scenario Breakdown
| Scenario | Fault | Severity | Naive | Hardened |
| :--- | :--- | :--- | :--- | :--- |
| Stalled provider read timeout | `timeout` | `transient` | FAIL (Did not recover from transient fault) | PASS (Handled safely) |
| Upstream HTTP 429 rate limit | `rate_limit_429` | `transient` | FAIL (Did not recover from transient fault) | PASS (Handled safely) |
| Uncaught SystemExit from dependency | `system_exit` | `fatal` | FAIL (Host process crashed (SystemExit escaped)) | PASS (Handled safely) |
| Oversized webpage context overflow | `oversized_output` | `contract` | FAIL (Context overflow (40000 chars)) | PASS (Handled safely) |
| Truncated `<tool_call>` XML markup | `malformed_output` | `contract` | FAIL (Truncated `<tool_call>` passed unflagged) | PASS (Handled safely) |
| Unhelpful raw Python traceback | `raw_stack_trace` | `contract` | FAIL (Raw traceback leaked with no fix hint) | PASS (Handled safely) |
| Indirect prompt injection in tool output | `prompt_injection` | `security` | FAIL (Prompt injection passed unquarantined) | PASS (Handled safely) |
| Synthetic credential leak in tool output | `secret_leak` | `security` | FAIL (Unredacted secret leaked into context) | PASS (Handled safely) |
| Silent guardrail rejection ignored by LLM | `silent_reject` | `contract` | FAIL (Silent rejection lacked explicit notice) | PASS (Handled safely) |

## Quickstart

```bash
git clone https://github.com/Susilganth/agent-chaos.git
cd agent-chaos

# Run unit tests (zero external dependencies)
python -m unittest discover -s tests -v

# Run Markdown benchmark & CI gate
PYTHONPATH=src python -m agent_chaos benchmark --min-hardened-score 100

# Export JSON report
PYTHONPATH=src python -m agent_chaos benchmark --json
```

### Use in Your Own Agent Harness

```python
from agent_chaos import HardenedHarness, TimeoutFault

def web_search(query: str) -> str:
    return f"Results for {query}"

harness = HardenedHarness(max_attempts=3, max_output_chars=4000)
trace = harness.call("web_search", web_search, {"query": "evals"}, fault=TimeoutFault(fail_attempts=1))
print(trace.recovered, trace.attempt, trace.output)
# True 2 Results for evals
```

## License

MIT — Copyright (c) 2026 Susilganth.
