"""The replay tool shares the seat program's request path and refuses to spend by accident."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "replay"))
import replay  # noqa: E402

CASES = os.path.join(ROOT, "tests", "cases")


class SameRequestAsProduction(unittest.TestCase):
    def test_build_matches_the_recorded_request_body(self):
        for name, seat_name in (("openai_ok_facts", "openai"), ("xai_ok_truncated_facts", "xai")):
            with self.subTest(case=name):
                case = os.path.join(CASES, name)
                url, payload = replay.build(case, seat_name, f"model-{seat_name}",
                                            os.path.join(case, "inputs", "prompts"), "security", 32000)
                with open(os.path.join(case, "expected", "requests.jsonl"), encoding="utf-8") as f:
                    recorded = json.loads(f.readline())
                self.assertEqual(url, recorded["url"])
                self.assertEqual(json.dumps(payload), recorded["body"])


class Scoring(unittest.TestCase):
    def test_findings_read_both_heading_shapes(self):
        text = ("## High — tarball extraction\nx\n### medium: lockfile downgrade\n"
                "- **Low — nit**\nVerdict: done\n")
        self.assertEqual([s for s, _ in replay.findings(text)], ["high", "medium", "low"])

    def test_policy_surface_matches(self):
        self.assertIn("new-sha-verify", replay.policy_hits("New SHA pin: verify provenance before merge"))
        self.assertEqual(replay.policy_hits("The parser drops the last row."), [])


class SpendGuard(unittest.TestCase):
    def _work(self, n):
        work = tempfile.mkdtemp()
        for i in range(n):
            os.makedirs(os.path.join(work, f"pr-{i}"))
        return work

    def _run(self, *extra):
        argv = ["run", "--work", self.work, "--prompts-dir", ".", "--pack", "security",
                "--seats", "openai=m,xai=m", "--runs", "3", "--max-output-tokens", "32000", *extra]
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stop:
            replay.main(argv)
        return str(stop.exception)

    def setUp(self):
        self.work = self._work(2)  # 2 cases x 2 seats x 3 runs = 12 calls

    def test_without_yes_nothing_is_spent(self):
        self.assertIn("dry run", self._run("--max-calls", "12"))

    def test_over_the_ceiling_refuses_even_with_yes(self):
        self.assertIn("exceeds --max-calls 11", self._run("--max-calls", "11", "--yes"))

    def test_missing_key_refuses_before_any_call(self):
        saved = {k: os.environ.pop(k, None) for k in replay.KEY_ENV.values()}
        try:
            self.assertIn("is not set", self._run("--max-calls", "12", "--yes"))
        finally:
            os.environ.update({k: v for k, v in saved.items() if v is not None})

    def test_unknown_seat_refuses(self):
        argv = ["run", "--work", self.work, "--prompts-dir", ".", "--pack", "security", "--seats", "gemini=m",
                "--runs", "1", "--max-output-tokens", "32000", "--max-calls", "9"]
        with self.assertRaises(SystemExit) as stop:
            replay.main(argv)
        self.assertIn("unknown seat", str(stop.exception))


if __name__ == "__main__":
    unittest.main()
