"""Replay recorded pull requests through the seats and score the reviews (unified-ai-review#18).

Manual only: no schedule, no CI. Each run spends real vendor money, so the tool states
the exact call count before spending and refuses to start without --max-calls and --yes.

    # 1. fetch each case's diff and trusted facts (no vendor calls)
    python3 replay/replay.py fetch --cases replay/cases.json --repo-dir ~/code/tap \\
        --context-lines 3 --cap-kb 1024 --work /tmp/replay
    # 2. call the seats; keys come from OPENAI_API_KEY / XAI_API_KEY in your environment
    python3 replay/replay.py run --work /tmp/replay --prompts-dir <prompts checkout> \\
        --pack security --seats openai=gpt-6.2-sol,xai=grok-4.7 --runs 3 --max-calls 200 --yes
    # 3. summarise for a human to confirm
    python3 replay/replay.py score --cases replay/cases.json --work /tmp/replay > baseline.md

Seat input, vendor payloads, retries and completion handling come from seat/seat.py,
the same code the seats job runs, so a replay sends what production would send.

Fidelity notes (also printed by `score`): capture diffs the PR's test merge commit
against its first parent at review time; `fetch` diffs the recorded merge commit
against its first parent, which is the same change unless the base moved under the
PR between its last review and its merge. A PR that never merged is diffed head against its
merge base with the recorded base. Trusted facts are read now, not at review
time, so `draft` and the commit list reflect the merged PR.

PR titles, bodies and diffs are attacker-controlled text. They are written to files and
passed to the seats as data; they never reach a shell command or a file name (file names
come from the PR number only). Vendor keys are read from the environment and never written.
"""

import argparse
import json
import os
import re
import subprocess  # nosec B404 - runs git and gh with argument lists, no shell
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "seat"))
import seat  # noqa: E402  (the production seat program)

KEY_ENV = {"openai": "OPENAI_API_KEY", "xai": "XAI_API_KEY"}
SETS = ("must-not-flag", "must-still-flag", "benign")

# Policy-surface findings the epic aims to cut by half (tap#908 done-test item 3). Matched
# against finding headings and bodies; a human confirms each one in the score output.
POLICY_SURFACE = {
    "config-edit": re.compile(r"(edits?|modif\w+|retarget\w*|touch\w*).{0,60}(reviewer|workflow|ci)\b.{0,40}(config|machinery|plumbing|surface)?", re.I),
    "body-not-evidence": re.compile(r"(body|description).{0,40}(not evidence|unverifiable|claims? (prior|previous) review)", re.I),
    "new-sha-verify": re.compile(r"(new|unfamiliar|bumped?).{0,30}\bsha\b.{0,60}(verify|provenance|confirm)", re.I),
}
FINDING = re.compile(r"^\s*(?:#{2,4}\s*|[-*]\s*\*\*)\s*(critical|high|medium|low)\b\s*[—:-]?\s*(.*)$", re.I | re.M)
CUT_OFF = "REVIEW CUT OFF"


def _run(args, **kw):
    return subprocess.run(args, check=True, capture_output=True, text=True, **kw)  # nosec B603 # nosemgrep


def load_cases(path):
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    for case in doc["cases"]:
        if case["set"] not in SETS:
            raise SystemExit(f"case {case['pr']}: set must be one of {SETS}, got {case['set']!r}")
        if not isinstance(case["pr"], int):
            raise SystemExit(f"case {case['pr']!r}: pr must be an integer")
    return doc


def case_dir(work, pr):
    return os.path.join(work, f"pr-{int(pr)}")


def fetch(args):
    doc = load_cases(args.cases)
    repo = doc["repository"]
    for case in doc["cases"]:
        pr = case["pr"]
        d = case_dir(args.work, pr)
        os.makedirs(os.path.join(d, "inputs", "diff"), exist_ok=True)
        os.makedirs(os.path.join(d, "inputs", "ctx"), exist_ok=True)
        info = json.loads(_run(["gh", "api", f"repos/{repo}/pulls/{pr}"]).stdout)
        if info.get("merged_at") and info.get("merge_commit_sha"):
            # Merged: the recorded merge commit against its first parent.
            merge = info["merge_commit_sha"]
            _run(["git", "-C", args.repo_dir, "fetch", "-q", "origin", merge])
            span, how = [f"{merge}^1", merge], f"merge {merge[:12]}"
        else:
            # Never merged (a closed PR still has its head ref): the head against its merge
            # base with the recorded base, which is what a test merge would have shown.
            head = info["head"]["sha"]
            _run(["git", "-C", args.repo_dir, "fetch", "-q", "origin", f"pull/{int(pr)}/head", info["base"]["sha"]])
            base = _run(["git", "-C", args.repo_dir, "merge-base", info["base"]["sha"], head]).stdout.strip()
            span, how = [base, head], f"unmerged, head {head[:12]} vs merge base {base[:12]}"
        diff = _run(["git", "-C", args.repo_dir, "diff", f"-U{args.context_lines}", *span]).stdout
        raw = diff.encode("utf-8")
        cap = args.cap_kb * 1024
        if len(raw) > cap:  # the same cut and marker as capture.yml
            diff = raw[:cap].decode("utf-8", errors="ignore") + (
                f"\n\n[unified-ai-review] DIFF TRUNCATED at {args.cap_kb}KiB (full size {len(raw)} bytes). "
                "Truncation is review-relevant: the tail of this PR was not seen.\n")
        with open(os.path.join(d, "inputs", "diff", "diff.patch"), "w", encoding="utf-8") as f:
            f.write(diff)
        author = info["user"]["login"]
        try:
            created = json.loads(_run(["gh", "api", f"users/{author}"]).stdout)["created_at"]
        except subprocess.CalledProcessError:
            created = "unknown"
        commits = json.loads(_run(["gh", "api", "--paginate", "--slurp",
                                   f"repos/{repo}/pulls/{pr}/commits?per_page=100"]).stdout)
        commits = [{"sha": c["sha"], "signature_verified": bool((c["commit"].get("verification") or {}).get("verified"))}
                   for page in commits for c in page]
        trusted = {  # the context job's shape (review.yml)
            "pr_number": info["number"], "repository": repo, "head_repo": info["head"]["repo"]["full_name"]
            if info["head"].get("repo") else None, "head_sha": info["head"]["sha"], "base_ref": info["base"]["ref"],
            "base_sha": info["base"]["sha"], "author": author, "author_association": info["author_association"],
            "author_account_created": created, "changed_files": info["changed_files"],
            "additions": info["additions"], "deletions": info["deletions"], "draft": info["draft"],
            "commits_listed": len(commits), "commits": commits,
        }
        with open(os.path.join(d, "inputs", "ctx", "trusted.json"), "w", encoding="utf-8") as f:
            json.dump(trusted, f, indent=2)
        with open(os.path.join(d, "inputs", "ctx", "untrusted.json"), "w", encoding="utf-8") as f:
            json.dump({"title": info["title"], "body": info.get("body") or ""}, f)
        if args.facts_file:
            text = open(args.facts_file, encoding="utf-8").read()
            with open(os.path.join(d, "inputs", "ctx", "facts.md"), "w", encoding="utf-8") as f:
                f.write(text)
            with open(os.path.join(d, "inputs", "ctx", "facts.json"), "w", encoding="utf-8") as f:
                json.dump({"path": os.path.basename(args.facts_file), "read_at_sha": "local-file",
                           "status": "ok", "bytes": len(text.encode()), "max_kb": 16}, f)
        print(f"PR {pr}: diff {len(diff.encode())} bytes, {how}")


def build(d, seat_name, model, prompts_dir, pack, max_out):
    """The exact (url, payload) the seats job would send for this case."""
    ctx = os.path.join(d, "inputs", "ctx")
    with open(os.path.join(d, "inputs", "diff", "diff.patch"), encoding="utf-8", errors="replace") as f:
        diff = f.read()
    with open(os.path.join(ctx, "trusted.json"), encoding="utf-8") as f:
        trusted = json.load(f)
    with open(os.path.join(ctx, "untrusted.json"), encoding="utf-8") as f:
        untrusted = json.load(f)
    with open(os.path.join(prompts_dir, "packs", pack, "prompt.md"), encoding="utf-8") as f:
        system_prompt = f.read()
    user_input = seat.assemble_input(trusted, untrusted, diff, seat.read_facts(ctx))
    return seat.build_request(seat_name, model, system_prompt, user_input, max_out)


def run(args):
    seats = dict(s.split("=", 1) for s in args.seats.split(","))
    for name in seats:
        if name not in seat.ENDPOINTS:
            raise SystemExit(f"unknown seat {name!r}; the seat program knows {sorted(seat.ENDPOINTS)}")
    cases = sorted(e for e in os.listdir(args.work) if e.startswith("pr-"))
    planned = len(cases) * len(seats) * args.runs
    print(f"{len(cases)} cases x {len(seats)} seats x {args.runs} runs = {planned} vendor calls "
          f"(each may retry up to 3 times on transient errors)")
    if planned > args.max_calls:
        raise SystemExit(f"refusing: {planned} planned calls exceeds --max-calls {args.max_calls}")
    if not args.yes:
        raise SystemExit("dry run: nothing spent. Re-run with --yes to call the vendors.")
    for name in seats:
        if not os.environ.get(KEY_ENV[name]):
            raise SystemExit(f"{KEY_ENV[name]} is not set")
    for c in cases:
        d = os.path.join(args.work, c)
        for name, model in seats.items():
            url, payload = build(d, name, model, args.prompts_dir, args.pack, args.max_output_tokens)
            for i in range(1, args.runs + 1):
                out = os.path.join(d, "runs", f"{name}-{i}.json")
                if os.path.exists(out):
                    continue  # resumable: a finished run is never paid for twice
                resp = seat.call_vendor(url, payload, os.environ[KEY_ENV[name]])
                record = {"seat": name, "model": model, "run": i, "pack": args.pack}
                if resp is None:
                    record.update(status="no-verdict", text="")
                else:
                    finish, cut = seat.completion(name, resp)
                    text = seat.extract_text(name, resp)
                    record.update(status="incomplete" if cut else "ok", finish=finish, text=text,
                                  usage=resp.get("usage"))
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with open(out, "w", encoding="utf-8") as f:
                    json.dump(record, f, indent=2)
                print(f"{c} {name} run {i}: {record['status']}")


def findings(text):
    return [(m.group(1).lower(), m.group(2).strip()) for m in FINDING.finditer(text or "")]


def policy_hits(text):
    return sorted(k for k, rx in POLICY_SURFACE.items() if rx.search(text or ""))


def score(args):
    doc = load_cases(args.cases)
    print("# Replay summary\n")
    print("Hint matches are keyword aids for a human, not verdicts. Confirm every row against the review text.\n")
    totals = {}
    for case in doc["cases"]:
        d = os.path.join(case_dir(args.work, case["pr"]), "runs")
        if not os.path.isdir(d):
            print(f"- PR {case['pr']}: no runs recorded\n")
            continue
        print(f"## PR {case['pr']} — {case['set']}\n\nLook for: {case['look_for']}\n")
        for name in sorted(os.listdir(d)):
            with open(os.path.join(d, name), encoding="utf-8") as f:
                rec = json.load(f)
            text = rec.get("text", "")
            fs = findings(text)
            hints = [h for h in case.get("hints", []) if h.lower() in text.lower()]
            above_low = [f for f in fs if f[0] != "low"]
            pol = policy_hits(text)
            cut = rec["status"] != "ok" or CUT_OFF in text
            t = totals.setdefault(rec["seat"], {"runs": 0, "cut": 0, "policy": 0, "sev": {}, "hit": 0, "recur": 0})
            t["runs"] += 1
            t["cut"] += cut
            t["policy"] += len(pol)
            for sev, _ in fs:
                t["sev"][sev] = t["sev"].get(sev, 0) + 1
            if case["set"] == "must-still-flag" and hints and fs:
                t["hit"] += 1
            if case["set"] == "must-not-flag" and hints and above_low:
                t["recur"] += 1
            print(f"- `{name}` {rec['model']} status={rec['status']} findings={len(fs)} "
                  f"(above low {len(above_low)}) hints={hints or '-'} policy={pol or '-'}")
            for sev, title in fs:
                print(f"    - {sev}: {title[:120]}")
        print()
    print("## Per seat\n")
    for name, t in sorted(totals.items()):
        print(f"- {name}: {t['runs']} runs; must-still-flag runs with a hint-matched finding: {t['hit']}; "
              f"must-not-flag runs with a hint-matched finding above low: {t['recur']}; "
              f"policy-surface matches: {t['policy']}; cut off or no verdict: {t['cut']}; "
              f"by severity: {t['sev']}")
    print("\nFidelity: replay diffs the recorded merge commit against its first parent; capture used the "
          "PR's test merge at review time. Trusted facts were read at replay time.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--cases", required=True)
    f.add_argument("--repo-dir", required=True, help="a local clone of the cases' repository")
    f.add_argument("--context-lines", type=int, required=True, help="as the consumer's diff-context-lines")
    f.add_argument("--cap-kb", type=int, required=True, help="as the consumer's diff-size-cap-kb")
    f.add_argument("--facts-file", help="a repo-facts file to give the seats, as repo-facts-path would")
    f.add_argument("--work", required=True)
    r = sub.add_parser("run")
    r.add_argument("--work", required=True)
    r.add_argument("--prompts-dir", required=True, help="a checkout of the prompts repo at the ref to test")
    r.add_argument("--pack", required=True)
    r.add_argument("--seats", required=True, help="seat=model pairs, comma-separated")
    r.add_argument("--runs", type=int, required=True, help="calls per case per seat; output varies run to run")
    r.add_argument("--max-output-tokens", type=int, required=True)
    r.add_argument("--max-calls", type=int, required=True, help="refuse to start above this many calls")
    r.add_argument("--yes", action="store_true", help="spend: without it, only the plan is printed")
    s = sub.add_parser("score")
    s.add_argument("--cases", required=True)
    s.add_argument("--work", required=True)
    a = p.parse_args(argv)
    {"fetch": fetch, "run": run, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
