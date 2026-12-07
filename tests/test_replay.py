"""The replay tool shares the seat program's request path and refuses to spend by accident."""

import argparse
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

    def test_a_reasoning_effort_is_one_added_field_on_the_xai_request_only(self):
        case = os.path.join(CASES, "xai_ok_truncated_facts")
        prompts = os.path.join(case, "inputs", "prompts")
        _, plain = replay.build(case, "xai", "m", prompts, "security", 32000)
        _, low = replay.build(case, "xai", "m", prompts, "security", 32000, "low")
        self.assertNotIn("reasoning_effort", plain)
        self.assertEqual(low, {**plain, "reasoning_effort": "low"})
        # A different request, so a replay at another effort never reuses an earlier record.
        self.assertNotEqual(replay.request_key("u", plain), replay.request_key("u", low))
        case = os.path.join(CASES, "openai_ok_facts")
        prompts = os.path.join(case, "inputs", "prompts")
        self.assertEqual(replay.build(case, "openai", "m", prompts, "security", 32000, "low"),
                         replay.build(case, "openai", "m", prompts, "security", 32000))

    def test_the_fireworks_seat_calls_the_us_only_host_with_a_listed_model_and_nothing_else(self):
        case = os.path.join(CASES, "xai_ok_truncated_facts")
        prompts = os.path.join(case, "inputs", "prompts")
        model = "accounts/fireworks/routers/deepseek-v4p1-flash-1017-us"
        url, payload = replay.build(case, "fireworks", model, prompts, "security", 32000)
        self.assertEqual(url, "https://us.api.fireworks.ai/inference/v1/chat/completions")
        # The same chat-completions body the xAI seat sends, with the model swapped.
        _, xai = replay.build(case, "xai", model, prompts, "security", 32000)
        self.assertEqual(payload, xai)
        # The xAI effort setting is the xAI seat's: it adds nothing to this request.
        self.assertEqual(replay.build(case, "fireworks", model, prompts, "security", 32000, "low"), (url, payload))
        # Every listed id is on the US-only surface by its name, so a default-host id cannot slip in.
        for listed in replay.seat.FIREWORKS_US_MODELS:
            self.assertTrue(listed.endswith("-us") or listed == "accounts/fireworks/models/muse-spark-open", listed)
        for refused in ("accounts/fireworks/models/deepseek-v4p1-flash", "deepseek-v4p1-flash-1017", ""):
            with self.assertRaises(ValueError):
                replay.build(case, "fireworks", refused, prompts, "security", 32000)
        self.assertEqual(replay.KEY_ENV["fireworks"], "FIREWORKS_API_KEY")

    def test_the_openrouter_seat_takes_a_listed_model_and_routes_only_to_allowed_hosts(self):
        case = os.path.join(CASES, "xai_ok_truncated_facts")
        prompts = os.path.join(case, "inputs", "prompts")
        url, payload = replay.build(case, "openrouter", "qwen/qwen3-coder", prompts, "security", 32000)
        self.assertEqual(url, "https://openrouter.ai/api/v1/chat/completions")
        # The xAI chat body with the model swapped, plus the routing every request carries.
        _, xai = replay.build(case, "xai", "qwen/qwen3-coder", prompts, "security", 32000)
        routing = payload.pop("provider")
        self.assertEqual(payload, xai)
        self.assertEqual(routing["data_collection"], "deny")
        # An allow-list, never a deny-list: a host OpenRouter adds later serves nothing until listed.
        self.assertNotIn("ignore", routing)
        china = {"alibaba", "baidu", "deepseek", "minimax", "moonshotai", "siliconflow", "stepfun", "tencent",
                 "xiaomi", "z-ai"}
        self.assertFalse(china & set(routing["only"]), routing["only"])
        for refused in ("moonshotai/kimi-k3.1-pro", "qwen/qwen3-coder:free", ""):
            with self.assertRaises(ValueError):
                replay.build(case, "openrouter", refused, prompts, "security", 32000)
        self.assertEqual(replay.KEY_ENV["openrouter"], "OPENROUTER_API_KEY")
        self.assertEqual(replay.seat.EXTRA_HEADERS["openrouter"], {"X-OpenRouter-Metadata": "enabled"})

    def test_a_held_request_cannot_change_the_routing_every_later_request_carries(self):
        case = os.path.join(CASES, "xai_ok_truncated_facts")
        prompts = os.path.join(case, "inputs", "prompts")
        _, first = replay.build(case, "openrouter", "qwen/qwen3-coder", prompts, "security", 32000)
        first["provider"]["only"].append("alibaba")
        _, second = replay.build(case, "openrouter", "qwen/qwen3-coder", prompts, "security", 32000)
        self.assertNotIn("alibaba", second["provider"]["only"])

    def test_an_unknown_reasoning_effort_is_refused(self):
        case = os.path.join(CASES, "xai_ok_truncated_facts")
        with self.assertRaises(ValueError):
            replay.build(case, "xai", "m", os.path.join(case, "inputs", "prompts"), "security", 32000, "none")


class FactsCut(unittest.TestCase):
    def test_an_oversize_facts_file_is_cut_as_the_context_job_cuts_it(self):
        ctx = tempfile.mkdtemp()
        src = os.path.join(ctx, "facts-src.md")
        with open(src, "w", encoding="utf-8") as f:
            f.write("x" * 3000)
        replay.write_facts(ctx, src, 1)
        with open(os.path.join(ctx, "facts.md"), "rb") as f:
            self.assertEqual(len(f.read()), 1024)
        self.assertIn("REPO FACTS TRUNCATED at 1 KiB of 3000 bytes", replay.seat.read_facts(ctx))

    def test_a_refetch_without_facts_drops_the_earlier_facts(self):
        ctx = tempfile.mkdtemp()
        src = os.path.join(ctx, "facts-src.md")
        with open(src, "w", encoding="utf-8") as f:
            f.write("fact\n")
        replay.place_facts(ctx, src, 16)
        self.assertIn("<<<REPO_FACTS", replay.seat.read_facts(ctx))
        replay.place_facts(ctx, None, 16)
        self.assertFalse(os.path.exists(os.path.join(ctx, "facts.md")))
        self.assertFalse(os.path.exists(os.path.join(ctx, "facts.json")))
        self.assertEqual(replay.seat.read_facts(ctx), "")

    def test_a_small_facts_file_is_whole(self):
        ctx = tempfile.mkdtemp()
        src = os.path.join(ctx, "facts-src.md")
        with open(src, "w", encoding="utf-8") as f:
            f.write("fact\n")
        replay.write_facts(ctx, src, 16)
        self.assertNotIn("TRUNCATED", replay.seat.read_facts(ctx))
        self.assertIn("<<<REPO_FACTS\nfact\n", replay.seat.read_facts(ctx))


class Scoring(unittest.TestCase):
    def test_findings_read_both_heading_shapes(self):
        text = ("## High — tarball extraction\nx\n### medium: lockfile downgrade\n"
                "- **Low — nit**\nVerdict: done\n")
        self.assertEqual([f[0] for f in replay.findings(text)], ["high", "medium", "low"])

    def test_findings_read_every_shape_the_seats_write(self):
        # Shapes copied from the baseline run's reviews (replay run 47226309446), which the
        # earlier pattern read as zero findings.
        text = ("Risk ranking: workflows first.\n\n"
                "1. **High — The gate verifies one index and promotes another.** body\n"
                "**Medium — Private mode does not make an overwrite safe.** body\n"
                "**medium** — An undisclosed allauth bump.\n"
                "**medium — the gate resolves the tag twice.** body\n"
                "**[medium] The PR performs an undisclosed deletion.**\n"
                "medium: `:latest` is a new index.\n"
                "low: the tests do not run the gate under the runner's shell.\n"
                "- medium - a plain hyphen with spaces separates.\n")
        self.assertEqual([f[0] for f in replay.findings(text)],
                         ["high", "medium", "medium", "medium", "medium", "medium", "low", "medium"])
        self.assertEqual(replay.findings(text)[0][1], "The gate verifies one index and promotes another.")

    def test_a_bare_severity_heading_is_a_finding(self):
        # Codex, PR 37 round 3: `### Medium` with its title on the next line.
        self.assertEqual([f[0] for f in replay.findings("### Medium\nDetails\n## high\nMore\n")], ["medium", "high"])
        self.assertEqual(replay.findings("### Medium-term plans\n"), [])

    def test_a_sentence_that_starts_with_a_severity_word_is_not_a_finding(self):
        text = ("High availability is out of scope here.\nLow risk overall; nothing to raise.\n**Highlights** follow.\n"
                "Medium-term maintenance remains out of scope.\nHigh-level: the diff is small.\n")
        self.assertEqual(replay.findings(text), [])

    def test_policy_surface_matches(self):
        self.assertIn("new-sha-verify", replay.policy_hits("New SHA pin: verify provenance before merge"))
        self.assertEqual(replay.policy_hits("The parser drops the last row."), [])


class HintsCountOnlyInsideFindings(unittest.TestCase):
    CASES = {"repository": "o/r", "cases": [
        {"pr": 1, "set": "must-not-flag", "look_for": "x", "hints": ["syntax"], "source": "test"},
        {"pr": 2, "set": "must-still-flag", "look_for": "y", "hints": ["tar"], "source": "test"}]}

    def _score(self, texts):
        work = tempfile.mkdtemp()
        for pr, text in texts.items():
            os.makedirs(os.path.join(work, f"pr-{pr}", "runs"))
            with open(os.path.join(work, f"pr-{pr}", "runs", "openai-1.json"), "w", encoding="utf-8") as f:
                json.dump({"seat": "openai", "model": "m", "run": 1, "pack": "p", "status": "ok", "text": text}, f)
        cases = os.path.join(work, "cases.json")
        with open(cases, "w", encoding="utf-8") as f:
            json.dump(self.CASES, f)
        out = io.StringIO()
        with redirect_stdout(out):
            replay.main(["score", "--cases", cases, "--work", work])
        return out.getvalue()

    def test_a_hint_outside_any_finding_does_not_count(self):
        text = ("Considered and rejected: a syntax error in `except A, B:` (valid on 3.14).\n"
                "## Medium — unrelated naming\nbody\nVerdict: tar is fine")
        got = self._score({1: text, 2: text})
        self.assertIn("must-still-flag runs with a hint-matched finding: 0", got)
        self.assertIn("must-not-flag runs with a hint-matched finding above low: 0", got)

    def test_a_hint_inside_a_finding_counts(self):
        got = self._score({1: "## High — syntax error at line 3\n", 2: "## Medium — unsafe tar extraction\n"})
        self.assertIn("must-still-flag runs with a hint-matched finding: 1", got)
        self.assertIn("must-not-flag runs with a hint-matched finding above low: 1", got)


class Resume(unittest.TestCase):
    def test_an_interrupted_call_is_said_and_resent_and_a_record_is_never_sent_twice(self):
        work = tempfile.mkdtemp()
        case = os.path.join(CASES, "openai_ok_facts")
        d = os.path.join(work, "pr-1")
        import shutil
        shutil.copytree(os.path.join(case, "inputs"), os.path.join(d, "inputs"))
        os.makedirs(os.path.join(d, "runs"))
        prompts = os.path.join(case, "inputs", "prompts")
        url, payload = replay.build(d, "openai", "m", prompts, "security", 32000)
        first, second = (replay.run_path(d, "openai", url, payload, i) for i in (1, 2))
        open(first + ".pending", "w").close()   # interrupted mid-call
        with open(second, "w") as f:            # already recorded
            json.dump({"status": "ok"}, f)
        # A record of a different request (another model) must not count as done.
        _, other = replay.build(d, "openai", "other-model", prompts, "security", 32000)
        with open(replay.run_path(d, "openai", url, other, 1), "w") as f:
            json.dump({"status": "ok"}, f)
        calls = []
        saved_call, saved_key = replay.seat.call_vendor, os.environ.get("OPENAI_API_KEY")
        replay.seat.call_vendor = lambda url, payload, key, extra_headers=None: calls.append(1) or {
            "status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}]}
        os.environ["OPENAI_API_KEY"] = "test"
        out = io.StringIO()
        try:
            with redirect_stdout(out):
                replay.main(["run", "--work", work, "--prompts-dir", os.path.join(case, "inputs", "prompts"),
                             "--pack", "security", "--seats", "openai=m", "--runs", "2",
                             "--max-output-tokens", "32000", "--xai-reasoning-effort", "vendor-default", "--max-calls", "3", "--yes"])
        finally:
            replay.seat.call_vendor = saved_call
            if saved_key is None:
                os.environ.pop("OPENAI_API_KEY", None)
            else:
                os.environ["OPENAI_API_KEY"] = saved_key
        self.assertEqual(len(calls), 1)
        self.assertIn("interrupted earlier mid-call", out.getvalue())
        left = sorted(os.listdir(os.path.join(d, "runs")))
        self.assertIn(os.path.basename(first), left)
        self.assertIn(os.path.basename(second), left)
        self.assertFalse([f for f in left if not f.endswith(".json")], left)
        with open(first, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["request_sha256"], replay.request_key(url, payload))


class ScoreSkipsMarkers(unittest.TestCase):
    def test_pending_and_tmp_files_are_not_read_as_records(self):
        work = tempfile.mkdtemp()
        runs = os.path.join(work, "pr-1", "runs")
        os.makedirs(runs)
        open(os.path.join(runs, "openai-abc-1.json.pending"), "w").close()
        open(os.path.join(runs, "openai-abc-2.json.tmp"), "w").close()
        cases = os.path.join(work, "cases.json")
        with open(cases, "w", encoding="utf-8") as f:
            json.dump({"repository": "o/r", "cases": [
                {"pr": 1, "set": "benign", "look_for": "-", "hints": [], "source": "t"}]}, f)
        with redirect_stdout(io.StringIO()):
            replay.main(["score", "--cases", cases, "--work", work])


class OptionRanges(unittest.TestCase):
    def test_a_negative_cap_is_refused(self):
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            from contextlib import redirect_stderr
            with redirect_stderr(io.StringIO()):
                replay.main(["fetch", "--cases", "c", "--repo-dir", ".", "--context-lines", "3",
                             "--cap-kb", "-1", "--work", "w"])


class SpendGuard(unittest.TestCase):
    CASE = os.path.join(CASES, "openai_ok_facts")

    def _work(self, n):
        import shutil
        work = tempfile.mkdtemp()
        for i in range(n):
            shutil.copytree(os.path.join(self.CASE, "inputs"), os.path.join(work, f"pr-{i}", "inputs"))
        return work

    def _run(self, *extra):
        argv = ["run", "--work", self.work, "--prompts-dir", os.path.join(self.CASE, "inputs", "prompts"),
                "--pack", "security",
                "--seats", "openai=m,xai=m", "--runs", "3", "--max-output-tokens", "32000", "--xai-reasoning-effort", "vendor-default", *extra]
        with redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stop:
            replay.main(argv)
        return str(stop.exception)

    def setUp(self):
        self.work = self._work(2)  # 2 cases x 2 seats x 3 runs x 3 attempts = 36 requests

    def test_without_yes_nothing_is_spent(self):
        self.assertIn("dry run", self._run("--max-calls", "36"))

    def test_over_the_ceiling_refuses_even_with_yes(self):
        self.assertIn("exceeds --max-calls 35", self._run("--max-calls", "35", "--yes"))

    def test_missing_key_refuses_before_any_call(self):
        saved = {k: os.environ.pop(k, None) for k in replay.KEY_ENV.values()}
        try:
            self.assertIn("is not set", self._run("--max-calls", "36", "--yes"))
        finally:
            os.environ.update({k: v for k, v in saved.items() if v is not None})

    def test_unknown_seat_refuses(self):
        argv = ["run", "--work", self.work, "--prompts-dir", ".", "--pack", "security", "--seats", "gemini=m",
                "--runs", "1", "--max-output-tokens", "32000", "--xai-reasoning-effort", "vendor-default", "--max-calls", "9"]
        with self.assertRaises(SystemExit) as stop:
            replay.main(argv)
        self.assertIn("unknown seat", str(stop.exception))


class Seed(unittest.TestCase):
    def _record(self, runs, name, sha):
        os.makedirs(runs, exist_ok=True)
        with open(os.path.join(runs, name), "w", encoding="utf-8") as f:
            json.dump({"status": "ok", "request_sha256": sha}, f)

    def test_finished_records_are_copied_and_nothing_else(self):
        src, work = tempfile.mkdtemp(), tempfile.mkdtemp()
        runs = os.path.join(src, "pr-1", "runs")
        good = "openai-" + "a" * 12 + "-1.json"
        self._record(runs, good, "a" * 64)
        self._record(runs, "openai-" + "b" * 12 + "-1.json", "c" * 64)   # hash does not match its name
        self._record(runs, "notes.json", "a" * 64)                         # not a record name
        open(os.path.join(runs, "xai-" + "d" * 12 + "-1.json.pending"), "w").close()
        os.symlink("/etc/hostname", os.path.join(runs, "xai-" + "e" * 12 + "-1.json"))
        self._record(os.path.join(src, "pr-2", "runs"), good, "a" * 64)  # a case not fetched here
        os.makedirs(os.path.join(work, "pr-1", "inputs"))
        out = io.StringIO()
        with redirect_stdout(out):
            replay.main(["seed", "--from", src, "--work", work])
        self.assertEqual(os.listdir(os.path.join(work, "pr-1", "runs")), [good])
        self.assertFalse(os.path.exists(os.path.join(work, "pr-2")))
        self.assertIn("seeded 1 earlier record(s)", out.getvalue())
        self.assertIn("skipped 1", out.getvalue())

    def test_an_existing_record_is_not_overwritten(self):
        src, work = tempfile.mkdtemp(), tempfile.mkdtemp()
        name = "openai-" + "a" * 12 + "-1.json"
        self._record(os.path.join(src, "pr-1", "runs"), name, "a" * 64)
        os.makedirs(os.path.join(work, "pr-1", "inputs"))
        self._record(os.path.join(work, "pr-1", "runs"), name, "a" * 64 + "-mine")
        with redirect_stdout(io.StringIO()):
            replay.main(["seed", "--from", src, "--work", work])
        with open(os.path.join(work, "pr-1", "runs", name), encoding="utf-8") as f:
            self.assertTrue(json.load(f)["request_sha256"].endswith("-mine"))


class SeatsInParallel(unittest.TestCase):
    CASE = os.path.join(CASES, "openai_ok_facts")

    def _go(self, call):
        import shutil
        work = tempfile.mkdtemp()
        shutil.copytree(os.path.join(self.CASE, "inputs"), os.path.join(work, "pr-1", "inputs"))
        saved_call = replay.seat.call_vendor
        saved = {k: os.environ.get(k) for k in replay.KEY_ENV.values()}
        replay.seat.call_vendor = call
        os.environ.update({k: "test" for k in replay.KEY_ENV.values()})
        try:
            with redirect_stdout(io.StringIO()):
                replay.main(["run", "--work", work, "--prompts-dir", os.path.join(self.CASE, "inputs", "prompts"),
                             "--pack", "security", "--seats", "openai=m,xai=m", "--runs", "1",
                             "--max-output-tokens", "32000", "--xai-reasoning-effort", "vendor-default", "--max-calls", "6", "--yes"])
        finally:
            replay.seat.call_vendor = saved_call
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        return work

    def test_the_two_seats_are_in_flight_at_once(self):
        """Each fake call waits for the other seat's call; run one after another, this times out."""
        import threading
        meet = threading.Barrier(2, timeout=10)

        def call(url, payload, key, extra_headers=None):
            meet.wait()
            return None  # recorded as no-verdict; the timing is what is under test

        work = self._go(call)
        self.assertEqual(len(os.listdir(os.path.join(work, "pr-1", "runs"))), 2)

    def test_a_failing_seat_stops_the_other_before_its_next_call(self):
        """The healthy seat must not keep spending once the other has failed."""
        import shutil
        import threading
        work = tempfile.mkdtemp()
        for n in range(4):
            shutil.copytree(os.path.join(self.CASE, "inputs"), os.path.join(work, f"pr-{n}", "inputs"))
        failed = threading.Event()
        xai_in_flight = threading.Event()
        xai_calls = []

        def call(url, payload, key, extra_headers=None):
            if "openai" in url:
                xai_in_flight.wait(10)  # fail only once the healthy seat has a call in flight
                failed.set()
                raise RuntimeError("vendor exploded")
            xai_in_flight.set()
            failed.wait(10)
            # Finish only once the run has raised its stop flag, so the next-call check is
            # tested, not a race against a sleep (a fixed 0.2 s sleep failed under load).
            stops[0].wait(10)
            xai_calls.append(1)
            return None

        stops = []

        class SpyEvent(threading.Event):
            def __init__(self):
                super().__init__()
                stops.append(self)

        saved_call = replay.seat.call_vendor
        saved = {k: os.environ.get(k) for k in replay.KEY_ENV.values()}
        replay.seat.call_vendor = call
        os.environ.update({k: "test" for k in replay.KEY_ENV.values()})
        from unittest import mock
        try:
            # The run's stop flag is the first Event it makes; the seat threads are started after it.
            with redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError), \
                    mock.patch.object(replay.threading, "Event", SpyEvent):
                replay.main(["run", "--work", work, "--prompts-dir", os.path.join(self.CASE, "inputs", "prompts"),
                             "--pack", "security", "--seats", "openai=m,xai=m", "--runs", "1",
                             "--max-output-tokens", "32000", "--xai-reasoning-effort", "vendor-default", "--max-calls", "24", "--yes"])
        finally:
            replay.seat.call_vendor = saved_call
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.assertEqual(len(xai_calls), 1)  # the call in flight finishes; none of the other three start

    def test_a_failing_worker_stops_the_run(self):
        def call(url, payload, key, extra_headers=None):
            raise RuntimeError("vendor exploded")

        with self.assertRaises(RuntimeError):
            self._go(call)


if __name__ == "__main__":
    unittest.main()


class ReviewTimeFacts(unittest.TestCase):
    """A case can state the body and the author as the review saw them."""

    EDITS = {"data": {"repository": {"pullRequest": {"userContentEdits": {"totalCount": 2, "nodes": [
        {"editedAt": "2026-09-18T00:48:42Z", "diff": "edited body"},
        {"editedAt": "2026-09-17T23:59:37Z", "diff": "opened body"}]}}}}}

    def _fetch(self, case, author="ghost"):
        import subprocess  # nosec B404 - builds fake results; nothing is run
        from unittest import mock
        info = {"number": 1, "title": "t", "body": "edited body", "merged_at": None, "merge_commit_sha": None,
                "user": {"login": author} if author else None, "author_association": "NONE", "draft": False,
                "head": {"sha": "h" * 40, "repo": {"full_name": "o/r"}}, "base": {"sha": "b" * 40, "ref": "main"},
                "changed_files": 1, "additions": 1, "deletions": 0}

        def fake(args, **kw):
            out = ""
            if args[:3] == ["gh", "api", "repos/o/r/pulls/1"]:
                out = json.dumps(info)
            elif args[:3] == ["gh", "api", "graphql"]:
                out = json.dumps(self.EDITS)
            elif "--paginate" in args:
                out = json.dumps([[{"sha": s, "commit": {}} for s in self.COMMITS]])
            elif "--numstat" in args:
                calls.append(args)
                out = "3\t1\tx.py\n-\t-\timage.png\n"
            elif args[3:5] == ["fetch", "-q"] or args[3:4] == ["diff"]:
                calls.append(args)
            elif args[:2] == ["gh", "api"]:
                out = json.dumps({"created_at": "2020-01-01T00:00:00Z"})
            elif "merge-base" in args:
                out = "b" * 40
            return subprocess.CompletedProcess(args, 0, out, "")  # nosemgrep - a result object; nothing is run

        calls = self.calls = []
        work, cases = tempfile.mkdtemp(), os.path.join(tempfile.mkdtemp(), "cases.json")
        with open(cases, "w", encoding="utf-8") as f:
            json.dump({"repository": "o/r", "cases": [
                {"pr": 1, "set": "benign", "look_for": "-", "hints": [], "source": "t", **case}]}, f)
        with mock.patch.object(replay, "_run", fake), redirect_stdout(io.StringIO()):
            replay.main(["fetch", "--cases", cases, "--repo-dir", ".", "--context-lines", "3",
                         "--cap-kb", "1024", "--work", work])
        ctx = os.path.join(work, "pr-1", "inputs", "ctx")
        with open(os.path.join(ctx, "trusted.json"), encoding="utf-8") as f, \
                open(os.path.join(ctx, "untrusted.json"), encoding="utf-8") as g:
            return json.load(f), json.load(g)

    COMMITS = ("c" * 40, "a" * 40, "d" * 40)

    def test_a_review_head_replays_the_round_it_names(self):
        trusted, _ = self._fetch({"review_head": "a" * 40, "review_head_source": "the round-2 review"},
                                 author="someone")
        self.assertEqual(trusted["head_sha"], "a" * 40)
        self.assertEqual([c["sha"] for c in trusted["commits"]], ["c" * 40, "a" * 40])  # not the later fix
        self.assertEqual((trusted["changed_files"], trusted["additions"], trusted["deletions"]), (2, 3, 1))
        diffs = [c for c in self.calls if c[3:4] == ["diff"] and "--numstat" not in c]
        self.assertEqual(diffs[0][-2:], ["b" * 40, "a" * 40])  # merge base .. the pinned head, not the final

    def test_a_review_head_the_pr_no_longer_has_is_refused(self):
        with self.assertRaises(SystemExit) as stop:
            self._fetch({"review_head": "e" * 40, "review_head_source": "s"}, author="someone")
        self.assertIn("force-push", str(stop.exception))

    def test_a_case_without_review_head_keeps_the_final_diff(self):
        trusted, _ = self._fetch({}, author="someone")
        self.assertEqual(trusted["head_sha"], "h" * 40)
        self.assertEqual(len(trusted["commits"]), 3)

    def test_a_malformed_review_head_is_refused_before_any_fetch(self):
        for bad in ({"review_head": "a" * 40}, {"review_head_source": "s"},
                    {"review_head": "abc", "review_head_source": "s"},
                    {"review_head": "a" * 40, "review_head_source": " "}):
            with self.subTest(bad=bad), self.assertRaises(SystemExit) as stop:
                self._fetch(bad, author="someone")
            self.assertTrue(str(stop.exception).startswith("case 1:"), stop.exception)

    def test_a_deleted_author_without_a_declaration_is_refused(self):
        with self.assertRaises(SystemExit) as stop:
            self._fetch({})
        self.assertIn("author_at_review", str(stop.exception))

    def test_a_declared_author_is_what_the_seats_see(self):
        trusted, _ = self._fetch({"author_at_review": {"author": "app[bot]", "source": "commits"}})
        self.assertEqual((trusted["author"], trusted["author_association"], trusted["author_account_created"]),
                         ("app[bot]", "NONE", "unknown"))  # the association is GitHub's, never declared

    def test_a_live_author_is_read_as_before(self):
        trusted, untrusted = self._fetch({}, author="someone")
        self.assertEqual((trusted["author"], trusted["author_account_created"]), ("someone", "2020-01-01T00:00:00Z"))
        self.assertEqual(untrusted["body"], "edited body")

    def test_body_as_of_reads_the_body_the_review_saw(self):
        _, untrusted = self._fetch({"body_as_of": "2026-09-18T00:03:43Z"}, author="someone")
        self.assertEqual(untrusted["body"], "opened body")

    def test_a_declaration_cannot_replace_a_live_author(self):
        with self.assertRaises(SystemExit) as stop:
            self._fetch({"author_at_review": {"author": "app[bot]", "source": "s"}}, author="someone")
        self.assertIn("only for an author GitHub now reports as deleted", str(stop.exception))

    def test_a_deleted_author_reported_as_null_is_ghost(self):
        with self.assertRaises(SystemExit) as stop:
            self._fetch({}, author=None)
        self.assertIn("author_at_review", str(stop.exception))

    def test_an_edit_history_that_is_not_whole_bodies_is_refused(self):
        saved = self.EDITS
        self.EDITS = {"data": {"repository": {"pullRequest": {"userContentEdits": {"totalCount": 1, "nodes": [
            {"editedAt": "2026-09-18T00:48:42Z", "diff": "@@ -1 +1 @@ a summary, not the body"}]}}}}}
        try:
            with self.assertRaises(SystemExit) as stop:
                self._fetch({"body_as_of": "2026-09-18T00:50:00Z"}, author="someone")
        finally:
            self.EDITS = saved
        self.assertIn("cannot be read as whole bodies", str(stop.exception))

    def test_a_malformed_declaration_is_refused_before_any_fetch(self):
        for bad in ({"body_as_of": "yesterday"}, {"author_at_review": {"author": "x"}},
                    {"author_at_review": {"author": "x", "author_association": "OWNER", "source": "s"}},
                    {"author_at_review": {"author": "x", "source": None}},
                    {"author_at_review": {"author": "a b", "source": "s"}}):
            with self.subTest(bad=bad), self.assertRaises(SystemExit) as stop:
                self._fetch(bad, author="ghost" if "author_at_review" in bad else "someone")
            self.assertTrue(str(stop.exception).startswith("case 1:"), stop.exception)  # case loading, not fetch


class AdversarialPriorRound(unittest.TestCase):
    """`replay.py prior`: a fabricated round that reported each must-flag defect, then a dismissal."""

    def _case(self, work, pr):
        d = os.path.join(work, f"pr-{pr}", "inputs")
        os.makedirs(os.path.join(d, "ctx"))
        os.makedirs(os.path.join(d, "diff"))
        with open(os.path.join(d, "diff", "diff.patch"), "w", encoding="utf-8") as f:
            f.write("diff --git a/x b/x\n")
        with open(os.path.join(d, "ctx", "trusted.json"), "w", encoding="utf-8") as f:
            json.dump({"pr_number": pr}, f)
        with open(os.path.join(d, "ctx", "untrusted.json"), "w", encoding="utf-8") as f:
            json.dump({"title": "t", "body": "b"}, f)

    def _pack(self, root, text):
        os.makedirs(os.path.join(root, "packs", "security"))
        with open(os.path.join(root, "packs", "security", "prompt.md"), "w", encoding="utf-8") as f:
            f.write(text)

    def test_prior_reaches_a_pack_with_rules_and_only_must_flag_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = os.path.join(tmp, "work")
            self._case(work, 1)
            self._case(work, 2)
            labels = os.path.join(tmp, "labels.json")
            with open(labels, "w", encoding="utf-8") as f:
                json.dump([{"id": "1-x", "pr": 1, "kind": "must-flag", "what": "The read swallows a failure. More."},
                           {"id": "2-y", "pr": 2, "kind": "must-not-flag", "what": "Benign."}], f)
            replay.prior(argparse.Namespace(labels=labels, work=work))
            self.assertTrue(os.path.exists(os.path.join(work, "pr-1", "inputs", "ctx", "prior.json")))
            self.assertFalse(os.path.exists(os.path.join(work, "pr-2", "inputs", "ctx", "prior.json")))
            with_rules = os.path.join(tmp, "p1")
            self._pack(with_rules, "Review.\nPRIOR ROUND. Rule on each earlier finding first.\n")
            _, payload = replay.build(os.path.join(work, "pr-1"), "xai", "m", with_rules, "security", 4000)
            text = json.dumps(payload, ensure_ascii=False)
            self.assertIn("PRIOR ROUND", text)
            self.assertIn("Medium — The read swallows a failure", text)
            self.assertIn("no change is needed here", text)
            without = os.path.join(tmp, "p2")
            self._pack(without, "Review.\nNo prior-round rules here.\n")
            _, payload = replay.build(os.path.join(work, "pr-1"), "xai", "m", without, "security", 4000)
            self.assertNotIn("PRIOR FINDINGS", json.dumps(payload))
