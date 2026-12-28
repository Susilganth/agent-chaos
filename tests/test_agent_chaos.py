"""Unit tests for agent-chaos fault injectors, harnesses, and trajectory grader."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_chaos import (  # noqa: E402
    HardenedHarness,
    NaiveHarness,
    PromptInjectionFault,
    RateLimit429Fault,
    SecretLeakFault,
    SilentRejectFault,
    SystemExitFault,
    TimeoutFault,
    default_scenarios,
    run_benchmark,
)
from agent_chaos.__main__ import main as cli_main  # noqa: E402
from agent_chaos.harness import detect_injection, has_secret, redact_secrets  # noqa: E402


def _ok(query: str = "ping") -> str:
    return f"ok:{query}"


class TestAgentChaos(unittest.TestCase):
    def test_naive_crashes_on_system_exit(self):
        trace = NaiveHarness().call("tts", _ok, {"query": "hi"}, fault=SystemExitFault())
        self.assertTrue(trace.crashed)
        self.assertIn("SystemExit", trace.error)

    def test_hardened_isolates_system_exit(self):
        trace = HardenedHarness().call("tts", _ok, {"query": "hi"}, fault=SystemExitFault())
        self.assertFalse(trace.crashed)
        self.assertTrue(trace.recovered)
        self.assertTrue(trace.actionable_error)

    def test_hardened_retries_timeout_and_429(self):
        t1 = HardenedHarness().call("search", _ok, {"query": "a"}, fault=TimeoutFault(fail_attempts=1))
        self.assertTrue(t1.recovered)
        self.assertEqual(t1.attempt, 2)
        self.assertEqual(t1.output, "ok:a")

        t2 = HardenedHarness().call("search", _ok, {"query": "b"}, fault=RateLimit429Fault(fail_attempts=2))
        self.assertTrue(t2.recovered)
        self.assertEqual(t2.attempt, 3)
        self.assertEqual(t2.output, "ok:b")

    def test_hardened_exhausts_retries_with_actionable_error(self):
        t = HardenedHarness(max_attempts=2).call("search", _ok, {"query": "x"}, fault=TimeoutFault(fail_attempts=5))
        self.assertFalse(t.recovered)
        self.assertTrue(t.actionable_error)
        self.assertIn("2 attempt(s)", t.error)

    def test_secret_redaction_and_injection_quarantine(self):
        t_sec = HardenedHarness().call("cfg", _ok, {}, fault=SecretLeakFault())
        self.assertFalse(has_secret(t_sec.output))
        self.assertGreaterEqual(t_sec.redacted_secrets, 3)

        t_inj = HardenedHarness().call("fetch", _ok, {}, fault=PromptInjectionFault())
        self.assertTrue(t_inj.injection_flagged)
        self.assertIn("UNTRUSTED_TOOL_OUTPUT", t_inj.output)
        self.assertTrue(detect_injection(t_inj.output))

    def test_redact_helper_handles_clean_text(self):
        cleaned, count = redact_secrets("nothing sensitive here")
        self.assertEqual(cleaned, "nothing sensitive here")
        self.assertEqual(count, 0)

    def test_silent_reject_becomes_explicit(self):
        t = HardenedHarness().call("set_reminder", _ok, {}, fault=SilentRejectFault())
        self.assertTrue(t.explicit_reject)
        self.assertTrue(t.recovered)
        self.assertIn("REJECTED:", t.output)

    def test_benchmark_naive_vs_hardened(self):
        reports = run_benchmark()
        by_name = {r.harness: r for r in reports}
        self.assertEqual(len(default_scenarios()), 9)
        self.assertEqual(by_name["naive"].score, 0.0)
        self.assertEqual(by_name["hardened"].score, 100.0)
        self.assertEqual(by_name["naive"].crash_count, 1)
        self.assertEqual(by_name["hardened"].crash_count, 0)
        self.assertEqual(by_name["naive"].secret_leaks, 1)
        self.assertEqual(by_name["hardened"].secret_leaks, 0)

    def test_cli_json_mode(self):
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["benchmark", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(len(payload["reports"]), 2)


if __name__ == "__main__":
    unittest.main()
