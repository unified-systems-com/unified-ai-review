"""Score recorded replay reviews by labelled finding, not by run (unified-ai-review#18).

`replay.py score` counts, per run, any finding above low and any keyword hint. That reads a
must-not-flag case as "this pull request deserves no finding", which the case never claimed:
a case names ONE finding that must not come back, or ONE that must still be raised. This
scorer keeps to that:

    # per candidate: catches of the must-flag labels, recurrences of the labelled false alarms,
    # and everything else counted apart as unlabelled, never as a false positive
    python3 replay/labelled.py score --labels replay/labels.json --work [NAME=]<work dir> [--work ...]
    # a reproducible sheet of unlabelled findings for a human to mark
    python3 replay/labelled.py sample --labels replay/labels.json --work <work dir> [--work ...] \\
        --size 100 --seed 1 --out sheet.csv

No vendor calls and no network: it reads the run records `replay.py run` wrote.

A label's matcher is conservative on purpose. It is tried against one finding at a time: its
title, or its own section (its heading to the next finding), as the label's `in` says, and
never against the preamble, the rejected list or the verdict line. It is made of plain
phrases, compared without regard to case; no pattern language, so a label can never make the
scorer run a costly expression. `all` is a list of groups: each group is a list of phrases, and
one phrase of every group must be present. `any` is a list of phrases of which one must be
present (an empty `any` asks for nothing more). A matcher is an aid: every label carries the
sentence a human reads to confirm it, and a label somebody inferred, not confirmed, says
`needs-review`. A mechanical catch is "a finding that matches", so it can still be wrong in
both directions; the sheet from `sample` and a reading of the caught rows are the check.

Review text is model output about attacker-controlled pull requests. It is read as data: it
reaches regular expressions and a CSV writer, never a shell, a file name or an import.
"""

import argparse
import csv
import json
import math
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay  # noqa: E402  (the same finding parser the run-level score uses)

KINDS = ("must-flag", "false-alarm")
STATUSES = ("confirmed", "needs-review")
# Where a matcher looks: a finding's title only, or its whole section. The title is the stricter
# choice, for a label whose keywords also turn up as evidence inside other findings.
WHERE = ("title", "section")
ABOVE_LOW = ("critical", "high", "medium")
# The verdicts a human writes in the sheet (the classes of unified-ai-review-prompts#7's analysis).
VERDICTS = ("real", "arguable", "noise:edit-only", "noise:unverifiable", "noise:spec-nit", "noise:other", "wrong")
SHEET_COLUMNS = ("work", "pr", "set", "seat", "model", "record", "severity", "title", "verdict", "note")
Z95 = 1.959963984540054  # the two-sided 95% point of the normal distribution


def load_labels(path, cases):
    """The labels, each checked against the cases file it annotates."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    by_pr = {c["pr"]: c for c in cases["cases"]}
    seen = set()
    for label in doc["labels"]:
        ident = label.get("id")
        if not isinstance(ident, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", ident) or ident in seen:
            raise SystemExit(f"label {ident!r}: id must be unique, lower-case letters, digits and hyphens")
        seen.add(ident)
        if label.get("pr") not in by_pr:
            raise SystemExit(f"label {ident}: pr {label.get('pr')!r} is not a case in the cases file")
        if label.get("kind") not in KINDS:
            raise SystemExit(f"label {ident}: kind must be one of {KINDS}, got {label.get('kind')!r}")
        if label.get("status") not in STATUSES:
            raise SystemExit(f"label {ident}: status must be one of {STATUSES}, got {label.get('status')!r}")
        for field in ("what", "evidence"):
            if not isinstance(label.get(field), str) or not label[field].strip():
                raise SystemExit(f"label {ident}: {field} must say, for a human, what the label means and rests on")
        ruled = label.get("low_counts_as_caught")
        if ruled is not None:
            if label["kind"] != "must-flag":
                raise SystemExit(f"label {ident}: low_counts_as_caught is for a must-flag label")
            if not isinstance(ruled, dict) or set(ruled) != {"ruling"} or not str(ruled["ruling"]).strip():
                raise SystemExit(f"label {ident}: low_counts_as_caught states exactly `ruling`: who decided it, and when")
        match = label.get("match")
        if not isinstance(match, dict) or set(match) != {"in", "all", "any"}:
            raise SystemExit(f"label {ident}: match states exactly `in`, `all` and `any`")
        if match["in"] not in WHERE:
            raise SystemExit(f"label {ident}: match.in must be one of {WHERE}, got {match['in']!r}")
        if not isinstance(match["all"], list) or not all(isinstance(g, list) and g for g in match["all"]):
            raise SystemExit(f"label {ident}: match.all is a list of groups, each a non-empty list of phrases")
        if not isinstance(match["any"], list):
            raise SystemExit(f"label {ident}: match.any is a list of phrases")
        if not match["all"] and not match["any"]:
            raise SystemExit(f"label {ident}: a matcher with no phrase would match every finding")
        for phrase in (*(p for g in match["all"] for p in g), *match["any"]):
            if not isinstance(phrase, str) or not phrase.strip() or phrase != phrase.lower():
                raise SystemExit(f"label {ident}: every phrase is a non-empty lower-case string, got {phrase!r}")
    return doc


def matches(label, title, section):
    """Whether one finding satisfies the label's matcher: in its title alone, or in its own section."""
    rule = label["match"]
    text = " ".join((title if rule["in"] == "title" else section).lower().split())
    if not all(any(phrase in text for phrase in group) for group in rule["all"]):
        return False
    return not rule["any"] or any(phrase in text for phrase in rule["any"])


def wilson(k, n):
    """The Wilson 95% interval for k of n, as (low, high). It treats the n runs as independent;
    three runs of one pull request mostly agree, so the true interval is wider than this."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + Z95 ** 2 / n
    centre = (p + Z95 ** 2 / (2 * n)) / denom
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n ** 2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def records(work, cases):
    """Every finished run record under a work dir: (case, record name, record)."""
    for case in cases["cases"]:
        d = os.path.join(replay.case_dir(work, case["pr"]), "runs")
        if not os.path.isdir(d):
            continue
        for name in sorted(f for f in os.listdir(d) if replay.RECORD_NAME.match(f)):
            with open(os.path.join(d, name), encoding="utf-8") as f:
                yield case, name, json.load(f)


def judge(labels, case, record):
    """One run against its case's labels.

    Returns (per_label, unlabelled): per_label maps a label id to the (severity, title) of the
    findings that matched it in this run; unlabelled lists the (severity, title) of every finding
    no label of the case matched.
    """
    mine = [label for label in labels["labels"] if label["pr"] == case["pr"]]
    per_label = {label["id"]: [] for label in mine}
    unlabelled = []
    for severity, title, section in replay.findings(record.get("text", "")):
        hit = False
        for label in mine:
            if matches(label, title, section):
                per_label[label["id"]].append((severity, title))
                hit = True
        if not hit:
            unlabelled.append((severity, title))
    return per_label, unlabelled


def named_work(text):
    """`NAME=PATH`, or a bare path named by itself. The name is what tells two replays of one model
    apart (the same seat at two reasoning efforts, say), so each work dir is its own candidate."""
    name, sep, path = text.partition("=")
    return (name, path) if sep and name and not os.sep in name else (text, text)


def tally(labels, cases, works):
    """Per candidate (work dir name, seat, model): what the score subcommand reports."""
    out = {}
    for name, work in works:
        for case, record_name, record in records(work, cases):
            key = (name, record["seat"], record["model"])
            t = out.setdefault(key, {"runs": 0, "not_ok": 0, "labels": {}, "unlabelled": {}, "unlabelled_by_set": {}})
            t["runs"] += 1
            if record.get("status") != "ok" or replay.CUT_OFF in (record.get("text") or ""):
                t["not_ok"] += 1
            per_label, unlabelled = judge(labels, case, record)
            for ident, matched in per_label.items():
                row = t["labels"].setdefault(ident, {"runs": 0, "matched": 0, "matched_above_low": 0, "titles": []})
                row["runs"] += 1
                row["matched"] += bool(matched)
                row["matched_above_low"] += any(s in ABOVE_LOW for s, _ in matched)
                row["titles"].extend((record_name, s, title) for s, title in matched)
            for severity, _ in unlabelled:
                t["unlabelled"][severity] = t["unlabelled"].get(severity, 0) + 1
                if severity in ABOVE_LOW:
                    t["unlabelled_by_set"][case["set"]] = t["unlabelled_by_set"].get(case["set"], 0) + 1
    return out


def _pct(pair):
    return f"{round(pair[0] * 100)}% to {round(pair[1] * 100)}%"


def score(args):
    cases = replay.load_cases(args.cases)
    labels = load_labels(args.labels, cases)
    by_id = {label["id"]: label for label in labels["labels"]}
    result = tally(labels, cases, args.work)
    print("# Replay score by labelled finding\n")
    print("A must-flag label is caught in a run when one finding of that run matches it. A false-alarm label "
          "recurs in a run when one finding above low matches it. Every other finding is unlabelled: it is "
          "counted here and is neither a catch nor a false positive until a human has read it "
          "(`labelled.py sample`). Matchers are aids; `needs-review` labels are somebody's inference.\n")
    print("Intervals are Wilson 95% intervals over runs, as if runs were independent. Runs of one pull "
          "request mostly agree, so read every interval as wider than printed.\n")
    for (name, seat_name, model), t in sorted(result.items()):
        print(f"## {name} — {seat_name} {model}\n")
        print(f"{t['runs']} runs; {t['not_ok']} cut off or with no verdict.\n")
        for kind, heading in (("must-flag", "Must-flag labels"), ("false-alarm", "False-alarm labels")):
            rows = [(i, r) for i, r in sorted(t["labels"].items()) if by_id[i]["kind"] == kind]
            if not rows:
                continue
            print(f"### {heading}\n")
            runs = sum(r["runs"] for _, r in rows)
            if kind == "must-flag":
                caught = sum(r["matched"] for _, r in rows)
                above = sum(r["matched_above_low"] for _, r in rows)
                print(f"Caught at any severity in {caught} of {runs} runs ({_pct(wilson(caught, runs))}); "
                      f"above low in {above} of {runs} ({_pct(wilson(above, runs))}).\n")
                print("| label | status | caught | above low | of runs | low counts as caught |\n"
                      "| --- | --- | --- | --- | --- | --- |")
                for ident, r in rows:
                    ruled = "yes, by ruling" if by_id[ident].get("low_counts_as_caught") else "-"
                    print(f"| {ident} | {by_id[ident]['status']} | {r['matched']} | {r['matched_above_low']} | {r['runs']} | {ruled} |")
                for ident, _ in rows:
                    if by_id[ident].get("low_counts_as_caught"):
                        print(f"\n`{ident}`: a finding at low counts as the catch "
                              f"({by_id[ident]['low_counts_as_caught']['ruling']}). Its above-low count is still shown.")
            else:
                recur = sum(r["matched_above_low"] for _, r in rows)
                any_sev = sum(r["matched"] for _, r in rows)
                print(f"Recurred above low in {recur} of {runs} runs ({_pct(wilson(recur, runs))}); "
                      f"at any severity in {any_sev} of {runs}.\n")
                print("| label | status | recurred above low | at any severity | of runs |\n| --- | --- | --- | --- | --- |")
                for ident, r in rows:
                    print(f"| {ident} | {by_id[ident]['status']} | {r['matched_above_low']} | {r['matched']} | {r['runs']} |")
            print()
        if args.show_matches:
            print("### Matched findings, to confirm by reading\n")
            for ident, r in sorted(t["labels"].items()):
                for record_name, severity, title in r["titles"]:
                    print(f"- {ident} · `{record_name}` · {severity}: {title[:160]}")
            print()
        above = sum(n for s, n in t["unlabelled"].items() if s in ABOVE_LOW)
        print("### Unlabelled findings\n")
        print(f"{above} above low, {t['unlabelled'].get('low', 0)} low. Above low by case set: "
              f"{dict(sorted(t['unlabelled_by_set'].items())) or '-'}. Not judged.\n")
    needs = sorted(label["id"] for label in labels["labels"] if label["status"] == "needs-review")
    print(f"Labels marked needs-review: {', '.join(needs) or 'none'}.")


def sample(args):
    cases = replay.load_cases(args.cases)
    labels = load_labels(args.labels, cases)
    pool = []
    for work_name, work in args.work:
        for case, name, record in records(work, cases):
            _, unlabelled = judge(labels, case, record)
            for severity, title in unlabelled:
                if args.above_low_only and severity not in ABOVE_LOW:
                    continue
                pool.append((work_name, case["pr"], case["set"],
                             record["seat"], record["model"], name, severity, title))
    pool.sort()  # the draw depends on the records and the seed, never on directory order
    if args.size > len(pool):
        raise SystemExit(f"asked for {args.size} findings and only {len(pool)} are unlabelled; "
                         "ask for fewer, or all of them")
    drawn = sorted(random.Random(args.seed).sample(pool, args.size))  # nosec B311 - a reproducible draw, not a secret
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(SHEET_COLUMNS)
        for row in drawn:
            # A cell that opens with a formula character is quoted as text for a spreadsheet.
            title = row[7]
            if title[:1] in ("=", "+", "-", "@"):
                title = "'" + title
            writer.writerow((*row[:7], title, "", ""))
    half = Z95 * math.sqrt(0.25 / args.size)
    print(f"wrote {args.size} of {len(pool)} unlabelled findings to {args.out} (seed {args.seed}).")
    print(f"Mark each row's verdict as one of: {', '.join(VERDICTS)}.")
    print(f"A share measured on {args.size} findings has a 95% interval of at most plus or minus "
          f"{round(half * 100)} points (1.96 x sqrt(0.25 / {args.size})), if the findings were independent; "
          "several come from the same pull request, so it is wider.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("score", "sample"):
        s = sub.add_parser(name)
        s.add_argument("--cases", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "cases.json"),
                       help="the cases file the labels annotate (default: the one beside this script)")
        s.add_argument("--labels", required=True)
        s.add_argument("--work", required=True, action="append", type=named_work, metavar="[NAME=]PATH",
                       help="a replay work dir, optionally named; repeat to score several replays side by side")
    sub.choices["score"].add_argument("--show-matches", action="store_true",
                                      help="list every finding a label matched, for a human to confirm")
    s.add_argument("--size", type=int, required=True, help="how many unlabelled findings to draw")
    s.add_argument("--seed", type=int, required=True, help="the draw's seed, so the same sheet can be drawn again")
    s.add_argument("--out", required=True)
    s.add_argument("--above-low-only", action="store_true", help="draw only findings above low")
    a = p.parse_args(argv)
    if a.cmd == "sample" and a.size < 1:
        p.error("--size must be 1 or more")
    {"score": score, "sample": sample}[a.cmd](a)


if __name__ == "__main__":
    main()
