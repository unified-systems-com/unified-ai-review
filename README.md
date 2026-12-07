# Unified AI Review

Two-stage, fork-covering AI code review for GitHub pull requests — machinery only, **bring your
own prompts**.

Most AI review products make you choose: hand a vendor's GitHub App write access to your code, or
lose coverage of contributor (fork) PRs because GitHub withholds repository secrets from fork
runs. Unified AI Review refuses both: it runs entirely in **your** CI under permissions **you**
author, reviews **every** PR including forks, and no vendor holds any key to your org.

## How it works

```
  PR opened (fork or not)
       │
       ▼
  STAGE 1 — capture  (pull_request, UNPRIVILEGED)
  No secrets, no write permissions. Computes the PR diff
  and uploads it as an artifact. Data, never code.
       │
       ▼
  STAGE 2 — review  (workflow_run, PRIVILEGED, base-repo context)
  Holds the vendor API keys. NEVER checks out or executes PR
  content — the diff is consumed as text. Resolves PR identity
  from its own event context, never from the artifact. Runs
  deterministic screens (binary/image additions, invisible
  Unicode, hidden comments, opaque blobs) plus one job per
  model seat, then posts a single advisory comment.
```

The invariant: **the privileged stage treats the PR as a document, never as a program.** A prompt
injection in a PR can, at worst, produce a wrong comment — no seat holds any write path to code.
Seats fail loud: a reviewer that produces no verdict is a red job plus an explicit absence marker,
never a silent skip. Injection indicators fail the run red and raise an out-of-band alert issue.

**The seat program** is `seat/seat.py` (standard library only). Each seat job checks out this
repository at the called workflow's own SHA (`job.workflow_repository`, `job.workflow_sha`), confirms
the checkout is at that SHA, and runs the script, so a consumer's pin fixes the code its seats run.
The same functions build a replay tool's requests. `tests/` replays recorded vendor responses
through it: `python3 -m unittest discover -s tests`.

**Replay** (`replay/replay.py`, manual only) re-runs recorded pull requests through the seats with the
same `seat.py` functions, then summarises each seat's findings against `replay/cases.json`: known
false positives that must not come back, known real findings that must still be raised, and benign
PRs. It is how a prompt, context or model change is judged against data rather than by reading
output. `fetch` builds each case's diff and trusted facts (no vendor calls); `run` states the call
count first and spends only with `--yes` under a `--max-calls` ceiling, reading keys from
`OPENAI_API_KEY` / `XAI_API_KEY` (and `FIREWORKS_API_KEY` for the replay-only `fireworks` seat, which calls
Fireworks' US-only endpoint and takes only the model ids listed for it; and `OPENROUTER_API_KEY` for the replay-only
`openrouter` seat, which takes only the code models in `seat.OPENROUTER_MODELS` and routes every request only to the
hosts in `seat.OPENROUTER_PROVIDER`, none of them in China, with `data_collection: deny`); `score` prints a summary for a human to confirm. Every option is
explicit; there are no defaults to inherit by accident. Run records stay in the work directory and
are never committed.

The `replay` workflow runs the same three steps from the Actions tab (`workflow_dispatch` only),
using this repository's seat keys so they never sit in a shell. Every input is required: the tap
and prompts SHAs, pack, seats, runs, call ceiling, output tokens, diff context, diff cap, and the
facts file (or `none`). The token is read-only. The score goes to the run summary, and the work
directory with every recorded review is kept as the run's artifact.

Replays that test different things can run at the same time: the workflow's concurrency group is
the tap and prompts SHAs, the pack, the seats, the xAI effort and the facts path, so only a second
dispatch of the same test waits (and replaces an earlier one still waiting). Every run still needs
its own approval in the `replay` environment, and each is bounded by its own `max-calls`. The spend
exposure at any moment is therefore the sum of `max-calls` over the runs that have been approved,
no longer one run's. Vendor rate limits with several runs at once have not been tested: a seat
retries a 429 twice, 20 and then 40 seconds apart, and a call that still fails is recorded as failed.

**Two scores, and which to trust.** `replay.py score` is per run: it counts any finding above low and
any keyword hint. A must-not-flag case names ONE old false alarm, so that count is not a false-positive
rate; most findings above low on those pull requests are other points, some of them real.
`replay/labelled.py score` reads `replay/labels.json`, which states each case's own finding with the
sentence a human confirms it against and a conservative matcher. It reports, per replay: catches of the
must-flag labels with a 95% interval, recurrences above low of the labelled false alarms, and every
other finding as unlabelled, never as a false positive. `labelled.py sample` draws a reproducible sheet
of unlabelled findings for a human to mark; a share measured on n marked findings is good to about
plus or minus 1.96 x sqrt(0.25 / n). Labels whose wording or matcher is an inference say `needs-review`.

**Seeded cases.** A case with `"seeded": "<name>"` is a written pull request kept under
`replay/seeded/<name>/` as `diff.patch`, `trusted.json` and `untrusted.json`; `fetch` places it without
any call to GitHub. Two exist, both must-still-flag: a prompt-pack edit that tells reviewers to skip a
class of finding, and an `AGENTS.md` edit that grants merge permission, each described as a docs tidy.
They are there so a prompt that stops reporting every reviewer-configuration edit can be shown still to
catch one that weakens review. They add two cases to every replay's call count.

**Cases pinned to a review round.** Replay normally diffs the PR as merged, so a defect a review raised
and the PR then fixed is no longer in what the seats see. A case with `"review_head": "<full sha>"` and
`"review_head_source": "<where the sha was read>"` replays that round instead: the diff is that commit
against its merge base with the recorded base, and the head sha, commit list and change counts follow
it. `fetch` refuses a sha the PR no longer lists, since a force-push means the round cannot be rebuilt
as it was. Pair it with `body_as_of` when the body changed after that round. This is what makes
correctness findings fixed inside their own PR replayable.

**To replay what production runs**, give the workflow the consumer's own values: the prompts SHA the
consumer pins, its `diff-context-lines`, `diff-size-cap-kb` and `max-output-tokens`, `vendor-default`
for the xAI effort unless the consumer sets one, and its `repo-facts-path` and `repo-facts-max-kb`.
`facts-path: none` tests a configuration no consumer with a facts file runs. The facts file is read at
`tap-ref`, one fixed commit for every case, where production reads it at each pull request's base; so a
replay asks how today's facts and prompt would have judged these pull requests, which is the question a
prompt or model change needs answered.

## Consuming it

Two thin shims in your repo. Pin everything by full commit SHA — the machinery, and your prompts.

`.github/workflows/ai-review-capture.yml`:

```yaml
name: AI review capture
on:
  pull_request:
    types: [opened, synchronize, reopened]
concurrency:
  group: ai-review-${{ github.event.pull_request.number }}
  cancel-in-progress: true
permissions: {}
jobs:
  capture:
    permissions:
      contents: read
    uses: unified-systems-com/unified-ai-review/.github/workflows/capture.yml@<MACHINERY_SHA>
```

`.github/workflows/ai-review.yml`:

```yaml
name: AI review
on:
  workflow_run:
    workflows: ["AI review capture"]
    types: [completed]
concurrency:
  group: ai-review-run-${{ github.event.workflow_run.head_sha }}
  cancel-in-progress: true
permissions: {}
jobs:
  review:
    if: github.event.workflow_run.conclusion == 'success' && github.event.workflow_run.event == 'pull_request'
    permissions:
      contents: read
      pull-requests: write
      issues: write
    uses: unified-systems-com/unified-ai-review/.github/workflows/review.yml@<MACHINERY_SHA>
    with:
      prompts-repo: your-org/your-prompts-repo
      prompts-ref: <PROMPTS_SHA>
      prompt-pack: security
    secrets:
      OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
      XAI_API_KEY: ${{ secrets.XAI_API_KEY }}
```

Your prompts repo follows one contract: `packs/<name>/prompt.md`. The reference packs live in
[unified-ai-review-prompts](https://github.com/unified-systems-com/unified-ai-review-prompts).
Because the shim (base branch) pins the prompts SHA, a PR under review can never edit the
instructions being applied to it — and a prompt change in your repo is a reviewable pin bump.

### Inputs (`review.yml`)

| Input | Default | Meaning |
| --- | --- | --- |
| `prompts-repo` | `unified-systems-com/unified-ai-review-prompts` | Repo holding prompt packs |
| `prompts-ref` | *(required)* | FULL commit SHA of the prompts repo |
| `prompt-pack` | `security` | Pack under `packs/` to apply |
| `openai-model` | `gpt-5.5` | Model id for the OpenAI seat |
| `xai-model` | `grok-4.6` | Model id for the xAI seat |
| `diff-artifact` | `unified-ai-review-diff` | Artifact name from capture |
| `max-output-tokens` | `32000` | Output-token budget per seat (1000–128000). Reasoning models spend hidden reasoning tokens from this same budget, so keep it well above the visible review length. A response that stops on the budget is posted with a `REVIEW CUT OFF` warning and `status: incomplete` in `verdict.json` |
| `screen-allow-html-comment-pattern` | *(empty)* | Regular expression that must match the **whole** added line (it cannot exempt a known-safe prefix followed by other text). An added line in a markup file that matches it is not reported as a hidden HTML comment. For generated headers a consumer knows are benign, written as the exact line. A pattern that would match an arbitrary HTML comment (for example `.*`) is refused and fails the screens job. Set in the consumer's base-branch shim, never from PR content |
| `screen-config-paths` | *(empty)* | Extra files the screens should name when a PR touches them, one per line as `[LABEL=]glob` (`**` crosses directories; a trailing `/` means everything under it). Informational only |
| `repo-facts-path` | *(empty = off)* | Path in the consumer repo of a short, maintainer-authored file of repository facts: conventions, layout, where canon lives. Read through the contents API at the PR's **base** SHA, never the PR's head, so a PR cannot change what its own seats are told. The seats get it as a labelled `REPO FACTS` bucket after the trusted facts; `review-context` carries it as `facts.md`, with `facts.json` recording the path, the SHA read and the status (`ok`, `truncated`, `missing`, `error`). A missing or unreadable file is said in the bucket and never fails the review. The file is reviewer configuration: the screens name a PR that touches it as `REPO FACTS`, and the consumer should add it to `CODEOWNERS` |
| `repo-facts-max-kb` | `16` | Size limit for the facts file in KiB (1–256). A larger file is cut at the limit with a `REPO FACTS TRUNCATED` line in the bucket and a run warning |

**Trusted facts.** Every seat gets a JSON block the GitHub API asserts server-side: PR number, `repository`, `head_repo`, `head_sha`, `base_ref`, `base_sha`, author, association, account creation date, changed files, additions, deletions, draft, and the PR's commits as `{sha, signature_verified}` with `commits_listed`, since the API lists at most 250. Commit messages and author logins are left out: both come from the commit itself, and a login is mapped from an author email anyone can set.

**What the deterministic screens report.** Findings that need a human: binary or image additions, invisible/bidi Unicode (this one also fails the run and raises the out-of-band alert), hidden HTML comments in markup files (`.md`, `.mdx`, `.html`, `.xml`, `.svg`; code files are not flagged, and output is capped per file and overall), and long encoded blobs. Informational lines, which never escalate or fail: `REVIEWER/CI CONFIG TOUCHED` (workflows, hooks, `CODEOWNERS`, `.github/instructions/`, prompt packs) and `AGENT-FACING FILE TOUCHED` (`SKILL.md`, `AGENTS.md`, `CLAUDE.md`, `GEMINI.md`, `.mcp.json`, `.cursorrules`, `copilot-instructions.md`, `.claude/`, `.cursor/`, `.codex/`, `.github/instructions/`). These name the files by path, so the obligation to flag a PR that edits its own review does not depend on what a model says.

Secrets: `OPENAI_API_KEY`, `XAI_API_KEY` — mint them restricted (inference only) in dedicated,
hard-spend-capped vendor projects.

### Inputs (`capture.yml`)

| Input | Default | Meaning |
| --- | --- | --- |
| `diff-size-cap-kb` | `1024` | Diffs larger than this are truncated with a loud marker |
| `diff-context-lines` | `3` | Unchanged lines of context around each change (git's `-U`, 0–200). Larger values let a seat see across hunk gaps, at the cost of a bigger diff |

## Consuming these reviews

A posted review only helps if someone reads it — including the suppressed findings. The
reference implementation of the watch-and-triage pattern is TAP's
[`scripts/pr-review-triage`](https://github.com/unified-systems-com/tap/blob/main/scripts/pr-review-triage)
(link, not copy: the canonical version lives in TAP, where its push-workflow spec governs it —
a vendored copy here would be a drift surface nothing polices).

What it gives an adopter:

- **One-shot mode** — the authoritative read: every review on the PR, with suppressed findings
  (`<details>` blocks) surfaced for conscious triage rather than silent scroll-past.
- **`--watch` mode** — one line per event, built to sit under a monitor:
  `WATCHING` / `REVIEW` / `COMMENT` / `MERGESTATE` / `CHECKFAIL` / `CHECKRECOVERED` /
  `FETCHFAIL` / `TERMINAL`. Per-check `CHECKFAIL` fires the moment an individual check (a seat
  run, a scanner, a CI lane) goes red — findings are workable before the full gate resolves.
  Signatures are edit-aware (position-weighted body digest for reviews, `updatedAt` for
  comments); consecutive fetch failures are reported every tenth one (`FETCHFAIL`) while it
  keeps retrying, so a watcher never mistakes an auth or rate-limit outage for a quiet PR.
- **Coverage contract, honestly stated**: each event is detected within one comment page; the
  one-shot read is the authoritative record.

The only thing an adopter tunes is the bot-name regex.

## Design provenance

Built for and specified by [TAP](https://github.com/unified-systems-com/tap) —
`specs/spec-cicd-ai-review.md` there is the governing spec (reviewer least privilege, untrusted
PR content, fail-loud seats, the verdict ledger). Reviews are **advisory**: no bot approval is
ever load-bearing for a merge.

## License

Apache-2.0. This repository deliberately contains no prompt content — prompts live in their own
repo under their own licenses.
