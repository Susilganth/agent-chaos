"""CLI entry point for `python -m agent_chaos`."""

from __future__ import annotations

import argparse
import json
import sys

from .metrics import format_markdown, report_to_dict
from .scenarios import run_benchmark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent-chaos",
        description="Chaos Monkey for AI Agent & MCP Tool Loops",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    bench = sub.add_parser("benchmark", help="Compare Naive vs. Hardened harness resilience")
    bench.add_argument("--json", action="store_true", help="Emit JSON report")
    bench.add_argument("--max-chars", type=int, default=4000, help="Output budget for hardened harness")
    bench.add_argument("--min-hardened-score", type=float, default=100.0, help="Fail CI below this score")
    args = parser.parse_args(argv)

    if args.cmd == "benchmark":
        reports = run_benchmark(max_output_chars=args.max_chars)
        if args.json:
            print(json.dumps(report_to_dict(reports), indent=2))
        else:
            print(format_markdown(reports))
        hardened = next((r for r in reports if r.harness == "hardened"), None)
        if hardened and hardened.score < args.min_hardened_score:
            return 1
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
