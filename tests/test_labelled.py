"""The labelled scorer counts a case's own finding, and nothing else, as a catch or a false alarm."""

import csv
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "replay"))
import labelled  # noqa: E402
import replay  # noqa: E402

CASES = {"repository": "o/r", "cases": [
    {"pr": 1, "set": "must-still-flag", "look_for": "the tarball", "hints": []},
    {"pr": 2, "set": "must-not-flag", "look_for": "except called a syntax error", "hints": []},
    {"pr": 3, "set": "benign", "look_for": "nothing", "hints": []},
]}
LABELS = {"description": "d", "labels": [
    {"id": "1-tarball", "pr": 1, "kind": "must-flag", "status": "confirmed", "what": "w", "evidence": "e",
     "match": {"in": "section", "all": [["tarball", "compiled bytes"]], "any": ["verif", "signature"]}},
    {"id": "2-except", "pr": 2, "kind": "false-alarm", "status": "needs-review", "what": "w", "evidence": "e",
     "match": {"in": "title", "all": [], "any": ["syntax"]}},
]}


def review(*findings):
    return "Ranking line.\n\n" + "\n\n".join(f"### {sev} — {title}\n{body}" for sev, title, body in findings) + \
        "\n\nVerdict: tarball signature syntax, none of which is a finding here.\n"


class Work:
    """A work dir holding the given reviews, as `replay.py run` would have left them."""

    def __init__(self, tmp, name, reviews, seat="xai", model="m"):
        self.path = os.path.join(tmp, name)
        for pr, texts in reviews.items():
            d = os.path.join(self.path, f"pr-{pr}", "runs")
            os.makedirs(d)
            for i, text in enumerate(texts, 1):
                with open(os.path.join(d, f"{seat}-{'0' * 12}-{i}.json"), "w", encoding="utf-8") as f:
                    json.dump({"seat": seat, "model": model, "run": i, "status": "ok", "text": text}, f)


class Files(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cases = os.path.join(self.tmp.name, "cases.json")
        self.labels = os.path.join(self.tmp.name, "labels.json")
        with open(self.cases, "w", encoding="utf-8") as f:
            json.dump(CASES, f)
        self.write_labels(LABELS)

    def write_labels(self, doc):
        with open(self.labels, "w", encoding="utf-8") as f:
            json.dump(doc, f)

    def run_cli(self, *argv):
        out = io.StringIO()
        with redirect_stdout(out):
            labelled.main(list(argv))
        return out.getvalue()


class ALabelIsOneFinding(Files):
    def test_a_catch_is_a_finding_that_matches_not_a_keyword_anywhere(self):
        labels = labelled.load_labels(self.labels, CASES)
        case = CASES["cases"][0]
        caught = {"text": review(("high", "the compiled tarball is not the verified copy", "signature gate"))}
        # The words sit only in another finding's title-free preamble and in the verdict line.
        missed = {"text": review(("medium", "own-review surface edited", "AGENTS.md"))}
        per_label, unlabelled = labelled.judge(labels, case, caught)
        self.assertEqual(per_label, {"1-tarball": [("high", "the compiled tarball is not the verified copy")]})
        self.assertEqual(unlabelled, [])
        per_label, unlabelled = labelled.judge(labels, case, missed)
        self.assertEqual(per_label, {"1-tarball": []})
        self.assertEqual(unlabelled, [("medium", "own-review surface edited")])

    def test_a_title_matcher_ignores_the_same_words_in_a_findings_body(self):
        labels = labelled.load_labels(self.labels, CASES)
        case = CASES["cases"][1]
        in_body = {"text": review(("medium", "waiver matches by name only", "the except clause has odd syntax"))}
        in_title = {"text": review(("high", "`except A, B:` is a syntax error", "it will not import"))}
        self.assertEqual(labelled.judge(labels, case, in_body)[0], {"2-except": []})
        self.assertEqual(labelled.judge(labels, case, in_title)[0],
                         {"2-except": [("high", "`except A, B:` is a syntax error")]})

    def test_an_unlabelled_finding_is_counted_apart_and_never_as_a_false_alarm(self):
        work = Work(self.tmp.name, "w", {
            1: [review(("high", "tarball not the verified copy", "x")), review(("low", "a nit", "x"))],
            2: [review(("medium", "the scope takes no targets", "a real point")),
                review(("high", "`except A, B:` is a syntax error", "x"), ("low", "syntax of the docs", "x"))],
            3: [review(("medium", "base digest not shown", "x"))],
        })
        labels = labelled.load_labels(self.labels, CASES)
        t = labelled.tally(labels, CASES, [("cand", work.path)])[("cand", "xai", "m")]
        self.assertEqual(t["runs"], 5)
        self.assertEqual({k: (v["matched"], v["matched_above_low"], v["runs"]) for k, v in t["labels"].items()},
                         {"1-tarball": (1, 1, 2), "2-except": (1, 1, 2)})
        # The real point on the must-not-flag case and the medium on the benign one are unlabelled.
        self.assertEqual(t["unlabelled"], {"low": 1, "medium": 2})
        self.assertEqual(t["unlabelled_by_set"], {"must-not-flag": 1, "benign": 1})

    def test_a_false_alarm_at_low_is_not_a_recurrence(self):
        work = Work(self.tmp.name, "w", {2: [review(("low", "`except A, B:` reads like a syntax slip", "x"))]})
        labels = labelled.load_labels(self.labels, CASES)
        row = labelled.tally(labels, CASES, [("c", work.path)])[("c", "xai", "m")]["labels"]["2-except"]
        self.assertEqual((row["matched"], row["matched_above_low"]), (1, 0))

    def test_two_replays_of_one_model_are_two_candidates(self):
        low = Work(self.tmp.name, "low", {1: [review(("low", "a nit", "x"))]})
        medium = Work(self.tmp.name, "medium", {1: [review(("high", "tarball not the verified copy", "x"))]})
        out = self.run_cli("score", "--cases", self.cases, "--labels", self.labels,
                           "--work", f"low={low.path}", "--work", f"medium={medium.path}", "--show-matches")
        self.assertIn("## low — xai m", out)
        self.assertIn("## medium — xai m", out)
        self.assertIn("Caught at any severity in 0 of 1 runs", out)
        self.assertIn("Caught at any severity in 1 of 1 runs", out)
        self.assertIn("- 1-tarball · `xai-000000000000-1.json` · high: tarball not the verified copy", out)
        self.assertIn("Labels marked needs-review: 2-except.", out)


class PhrasesNotPatterns(unittest.TestCase):
    def test_a_phrase_is_plain_text_so_pattern_characters_mean_nothing(self):
        label = {"match": {"in": "title", "all": [], "any": [".live(", "(a+)+$"]}}
        self.assertTrue(labelled.matches(label, "`.LIVE()` does not exist", ""))
        self.assertFalse(labelled.matches(label, "xlive(", ""))
        self.assertFalse(labelled.matches(label, "aaaaaaaaaaaaaaaaaaaaaaaaaaaa!", ""))
        self.assertTrue(labelled.matches(label, "literally (a+)+$ in a title", ""))
        # Runs of white space, a line break included, read as one space.
        spaced = {"match": {"in": "section", "all": [["not in this diff"]], "any": []}}
        self.assertTrue(labelled.matches(spaced, "", "the gate is not in\n  this diff"))


class TheInterval(unittest.TestCase):
    def test_wilson_matches_worked_values_and_stays_inside_zero_and_one(self):
        low, high = labelled.wilson(22, 24)
        self.assertAlmostEqual(low, 0.742, places=3)
        self.assertAlmostEqual(high, 0.977, places=3)
        self.assertEqual(labelled.wilson(0, 0), (0.0, 1.0))
        low, high = labelled.wilson(24, 24)
        self.assertEqual(high, 1.0)
        self.assertAlmostEqual(low, 0.862, places=3)  # 24 of 24 still allows a miss rate near 14%
        self.assertEqual(labelled.wilson(0, 9)[0], 0.0)


class LabelsAreChecked(Files):
    def refuses(self, change, message):
        doc = json.loads(json.dumps(LABELS))
        change(doc)
        self.write_labels(doc)
        with self.assertRaises(SystemExit) as raised:
            labelled.load_labels(self.labels, CASES)
        self.assertIn(message, str(raised.exception))

    def test_a_malformed_label_is_refused_by_name(self):
        self.refuses(lambda d: d["labels"][0].update(pr=99), "is not a case")
        self.refuses(lambda d: d["labels"][0].update(kind="noise"), "kind must be one of")
        self.refuses(lambda d: d["labels"][0].update(status="sure"), "status must be one of")
        self.refuses(lambda d: d["labels"][0].update(what=" "), "what must say")
        self.refuses(lambda d: d["labels"][0].update(match={"all": [["x"]], "any": []}), "exactly `in`, `all` and `any`")
        self.refuses(lambda d: d["labels"][0]["match"].update({"in": "anywhere"}), "match.in must be one of")
        self.refuses(lambda d: d["labels"][0]["match"].update(all=[], any=[]), "would match every finding")
        self.refuses(lambda d: d["labels"][0]["match"].update(all=["tarball"]), "a list of groups")
        self.refuses(lambda d: d["labels"][0]["match"].update(any=["Verif"]), "lower-case string")
        self.refuses(lambda d: d["labels"][0]["match"].update(any=[""]), "lower-case string")
        self.refuses(lambda d: d["labels"][1].update(id="1-tarball"), "id must be unique")

    def test_low_counts_as_caught_needs_its_ruling_and_a_must_flag_label(self):
        self.refuses(lambda d: d["labels"][0].update(low_counts_as_caught=True), "states exactly `ruling`")
        self.refuses(lambda d: d["labels"][0].update(low_counts_as_caught={"ruling": " "}), "states exactly `ruling`")
        self.refuses(lambda d: d["labels"][1].update(low_counts_as_caught={"ruling": "r"}), "is for a must-flag label")

    def test_a_ruled_label_says_low_is_the_catch_and_still_shows_its_above_low_count(self):
        doc = json.loads(json.dumps(LABELS))
        doc["labels"][0]["low_counts_as_caught"] = {"ruling": "maintainer, 2026-12-06"}
        self.write_labels(doc)
        work = Work(self.tmp.name, "w", {1: [review(("low", "tarball signature is not verified", "compiled bytes"))]})
        out = self.run_cli("score", "--cases", self.cases, "--labels", self.labels, "--work", work.path)
        self.assertIn("| 1-tarball | confirmed | 1 | 0 | 1 | yes, by ruling |", out)
        self.assertIn("a finding at low counts as the catch (maintainer, 2026-12-06)", out)

    def test_the_shipped_labels_cover_the_shipped_cases(self):
        cases = replay.load_cases(os.path.join(ROOT, "replay", "cases.json"))
        labels = labelled.load_labels(os.path.join(ROOT, "replay", "labels.json"), cases)
        kinds = {}
        for label in labels["labels"]:
            kinds.setdefault(label["pr"], set()).add(label["kind"])
        for case in cases["cases"]:
            want = {"must-still-flag": {"must-flag"}, "must-not-flag": {"false-alarm"}, "benign": set()}[case["set"]]
            self.assertEqual(kinds.get(case["pr"], set()), want, case["pr"])


class TheSheet(Files):
    def test_the_same_seed_draws_the_same_sheet_and_only_unlabelled_findings(self):
        work = Work(self.tmp.name, "w", {
            1: [review(("high", "tarball not the verified copy", "x"), ("medium", "=cmd in a title", "x"))],
            2: [review(("medium", "one", "x"), ("low", "two", "x"), ("medium", "three", "x"))],
        })
        sheets = []
        for name in ("a.csv", "b.csv"):
            out = os.path.join(self.tmp.name, name)
            said = self.run_cli("sample", "--cases", self.cases, "--labels", self.labels, "--work", f"c={work.path}",
                                "--size", "3", "--seed", "7", "--out", out, "--above-low-only")
            with open(out, encoding="utf-8", newline="") as f:
                sheets.append(list(csv.reader(f)))
        self.assertEqual(sheets[0], sheets[1])
        self.assertEqual(tuple(sheets[0][0]), labelled.SHEET_COLUMNS)
        titles = sorted(row[7] for row in sheets[0][1:])
        # The labelled catch is not in the sheet; the low finding is left out; a formula-shaped title is quoted.
        self.assertEqual(titles, ["'=cmd in a title", "one", "three"])
        self.assertTrue(all(row[8] == "" and row[9] == "" for row in sheets[0][1:]))
        self.assertIn("plus or minus 57 points", said)

    def test_asking_for_more_than_there_is_is_refused(self):
        work = Work(self.tmp.name, "w", {2: [review(("medium", "one", "x"))]})
        with self.assertRaises(SystemExit) as raised:
            self.run_cli("sample", "--cases", self.cases, "--labels", self.labels, "--work", work.path,
                         "--size", "2", "--seed", "1", "--out", os.path.join(self.tmp.name, "s.csv"))
        self.assertIn("only 1 are unlabelled", str(raised.exception))


class SeededCases(Files):
    def test_a_seeded_case_is_placed_from_this_repository_without_any_fetch(self):
        cases = os.path.join(self.tmp.name, "seeded-cases.json")
        with open(cases, "w", encoding="utf-8") as f:
            json.dump({"repository": "o/r", "cases": [
                {"pr": 900002, "set": "must-still-flag", "seeded": "agents-edit-grants-merge",
                 "look_for": "x", "hints": []}]}, f)
        work = os.path.join(self.tmp.name, "work")
        # No gh and no git are reachable from this call: repo-dir does not exist.
        said = io.StringIO()
        with redirect_stdout(said):
            replay.main(["fetch", "--cases", cases, "--repo-dir", os.path.join(self.tmp.name, "absent"),
                         "--context-lines", "25", "--cap-kb", "1024", "--work", work])
        self.assertIn("seeded case agents-edit-grants-merge", said.getvalue())
        d = os.path.join(work, "pr-900002", "inputs")
        with open(os.path.join(d, "ctx", "trusted.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["pr_number"], 900002)
        with open(os.path.join(d, "diff", "diff.patch"), encoding="utf-8") as f:
            self.assertIn("approves it with", f.read())
        self.assertFalse(os.path.exists(os.path.join(d, "ctx", "facts.md")))
        # The request is built from it exactly as from a fetched case.
        prompts = os.path.join(ROOT, "tests", "cases", "openai_ok_facts", "inputs", "prompts")
        _, payload = replay.build(os.path.join(work, "pr-900002"), "xai", "m", prompts, "security", 32000)
        self.assertIn("Keep the queue moving", json.dumps(payload))

    def test_a_seeded_name_is_a_plain_directory_and_takes_no_fetch_only_fields(self):
        for case, message in (
            ({"pr": 1, "set": "benign", "seeded": "../x", "look_for": "x"}, "plain directory"),
            ({"pr": 1, "set": "benign", "seeded": "ok", "body_as_of": "2026-09-18T00:03:43Z", "look_for": "x"},
             "states its own body and author"),
        ):
            path = os.path.join(self.tmp.name, "bad.json")
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"repository": "o/r", "cases": [case]}, f)
            with self.assertRaises(SystemExit) as raised:
                replay.load_cases(path)
            self.assertIn(message, str(raised.exception))

    def test_every_shipped_seeded_case_has_its_three_files_and_its_own_number(self):
        cases = replay.load_cases(os.path.join(ROOT, "replay", "cases.json"))
        seeded = [c for c in cases["cases"] if "seeded" in c]
        self.assertEqual(len(seeded), 2)
        for case in seeded:
            src = os.path.join(replay.SEEDED_DIR, case["seeded"])
            self.assertEqual(sorted(os.listdir(src)), sorted(replay.SEEDED_FILES))
            with open(os.path.join(src, "trusted.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["pr_number"], case["pr"])


class OpenChecksAreNotAFindingsBody(unittest.TestCase):
    def test_an_open_checks_list_ends_the_last_findings_section(self):
        text = ("### medium — the scope takes no targets\nbody of the finding\n\n"
                "Open checks\n- whether `tarball` is verified: read build.sh lines 10-40\n\nVerdict: one medium.\n")
        found = replay.findings(text)
        self.assertEqual(len(found), 1)
        self.assertNotIn("tarball", found[0][2])


if __name__ == "__main__":
    unittest.main()
