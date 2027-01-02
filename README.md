# session-parsers

Transcript parsers for Claude Code, Kimi, Codex and Pi agent sessions.

## Install

Needs Python 3.14 or newer (`python3 --version`) and `curl`. Where `python3`
is older, put the newer one's name, such as `python3.14`, in the block below.

Not on PyPI. Every release publishes the wheel with a `SHA256SUMS` file beside
it. The block downloads both from the latest release, checks the wheel against
the file and installs it into a virtual environment of its own:

```sh
release=https://github.com/Nitjsefnie-Harness-Commons/session-parsers/releases/latest/download
venv=~/.local/share/session-parsers
curl -fLO "$release/SHA256SUMS" &&
  wheel=$(awk '{print $2}' SHA256SUMS) &&
  curl -fLO "$release/$wheel" &&
  sha256sum -c SHA256SUMS &&
  python3 -m venv "$venv" &&
  "$venv/bin/pip" install "./$wheel"
```

- **Run:** the commands are in `~/.local/share/session-parsers/bin`; add it to
  your `PATH`.
- **Update:** run the block again.
- **Remove:** `rm -r ~/.local/share/session-parsers`.

| Tool | Reads |
|---|---|
| `parse-session` | Claude Code session JSONL (`~/.claude/projects/<slug>/<uuid>.jsonl`) |
| `parse-wire` | Kimi `wire.jsonl` |
| `parse-codex` | Codex rollout JSONL (`~/.codex/sessions/`) |
| `parse-pi` | Pi session JSONL (`~/.pi/agent/sessions/`) |

Each takes `--help`, and each reports its own version with `--version`. A
file that cannot be read or written is one error line and a non-zero exit
code; a directory's other files are still reported.

`parse-session <file> --stats` on a short session:

```text
SESSION STATISTICS
========================================
Start:      2026-12-01 10:00:00 UTC  (event span)
End:        2026-12-01 10:00:46 UTC  (event span)
Duration:   0m 46s  (wall, event span)
Req start:  2026-12-01 10:00:06 UTC
Req end:    2026-12-01 10:00:46 UTC
Req span:   0m 40s  (wall, request span)
Events:     10
User msgs:  1
Prompts:    1
Asst msgs:  1
Thinking:   0
Tool calls: 4
Results:    4 (0 errors)

TOOL USAGE:
  Bash                    2
  Read                    1
  Edit                    1

NOTABLE GAPS (>10s):
  L5->L6     16.0s  [stall]  RESULT Read  ->  TOOL Edit
```

`parse-session --cache` prices each request the way claudit does, at the
rates for its own model, timestamp and serving provider (`message.provider`)
in `session_parsers/pricing.json`, a verbatim copy of claudit's
`src/pricing.json`: long-context bands apply per request, cache writes with
no `ephemeral_5m`/`ephemeral_1h` split bill at the 1-hour rate, and each web
search adds its per-search fee. A model no rate row matches is priced at a
fallback rate that a `NOTE` line names. For one session file the report ends
with the tokens and cost of its subagents (`<name>/subagents/**/agent-*.jsonl[.xz]`),
summed apart from the session's own, and the cost of both; `--range` leaves
them out, and a directory counts every file in it as one. `parse-codex --cache` prices from
the same file the same way, at each request's model, timestamp and service
tier (Fast mode is `priority`), with the per-search fee for each
`web_search_call`; a tier without a factor for the model is priced at the
standard rate and named in a `NOTE` line. `parse-wire --cache` does the
same at each request's model and timestamp, cache writes at the 1-hour rate.
Updating the rates means copying claudit's file over that one.

`parse-session --written` prints every path a session wrote or created, one
per line and sorted: the `Edit`, `Write` and `NotebookEdit` calls' files and
the paths its `Bash` commands write, by claudit's shell write model (only a
path the command text names, resolved against the cwd as its own `cd`s move
it, in loop and `if` bodies, behind `sudo`, `env` or `time` and in a literal
`bash -c` string too; a `~`-led target, or a relative one after `cd ~`,
`cd -` or a `cd` that may not have run, is left out).
A session file's `<name>/subagents/**/agent-*.jsonl[.xz]` transcripts count
too, a Workflow's agents included. A call that errored wrote nothing, unless a shell
result opens with `Exit code N`: that command ran. `--existing` keeps only
the paths still on disk.

`parse-wire --stats` follows claudit's session duration: `Start`, `End` and
`Duration` span every event and are labelled the event span, and `Req span`
spans the billed requests only, to the whole second with halves up (omitted
with no billed request). `--stats` counts typed prompts as `User msgs` and
billed turns as `Turns`. `--turns` lists a turn that billed no request as
`unbilled` and ends with `Total: N turns (M incl. unbilled)`.
`--reply-latency` times a reply from its prompt, steer delivery or turn's user
message to the first stamped assistant output (a legacy turn with none ends at
its billed request). `--cache` prints the canonical model label (`kimi-k3`,
`kimi-k2-7-code` or `kimi-k2-6`) as `Detected model`. `--edits` counts lines
the way claudit does; an errored edit of either shape counts 0 lines and is
marked `[ERROR]`.

## Development

```sh
python3 -m pytest tests/                                         # the suite
python3 -m pytest -n auto tests/                                 # the same, in parallel
git ls-files -co --exclude-standard '*.py' | xargs pylint        # lint
git ls-files -co --exclude-standard '*.py' | xargs pycodestyle   # lint
pyright                                                          # types
pip-audit -r requirements-dev.txt -r requirements-test.txt       # audit
actionlint .github/workflows/*.yml && zizmor .github/workflows/  # workflows
```

`pip install -r requirements-dev.txt -r requirements-test.txt` gets the
pinned toolchain. Use `-co --exclude-standard`, not a bare `git ls-files`:
a brand-new module is untracked until you stage it, and pylint would
otherwise report a clean run over every file except the one you just
wrote.

`actionlint` here is the `Nitjsefnie-OSC/actionlint` 1.7.12-queue.3 build
the `actionlint` workflow installs: stock 1.7.12 rejects the `queue: max`
key.

Coverage:

```sh
python3 -m coverage run --source=session_parsers -m pytest tests/
python3 -m coverage report
```

One pytest process, without `-n auto`, so a single data file covers every
test. CI measures coverage through `Nitjsefnie-Actions/test-ratchet`: the
`report` job in `ci gate` gates the `ubuntu-latest-py3.15` cell's Python
coverage against the floor in `.github/ci-thresholds.json` (`coverage.python`),
a record of this repository's own measured coverage rather than a value shared
with other repositories; on a push to `main` it raises the record as coverage
climbs and commits it with the `main-push` environment's deploy key. Never
lower the floor to turn a build green.

### CI

| Workflow | What it does |
| --- | --- |
| `ci gate` | Runs on every pull request, push to `main` and manual run, but not on a push that changes only `.github/ci-thresholds.json`, `.github/comment-share.json`, `.github/size-baseline.json` or `.github/test-times.json`: the run that produced those records has tested the same code. A change limited to Markdown (`*.md`), the root `LICENSE` or the root `.gitignore` skips `lint`, `types`, `tests` (and with it `report`), `audit`, `codeql` and `actionlint`. Other changes skip `actionlint` unless they touch a workflow or `.github/dependabot.yml`. The comparison uses the pull request base or the previous tip for default-branch pushes. All six checks run on a missing or empty diff or a manual run. The `aggregate` job fails on a failed, cancelled or unexpectedly skipped check, a committed merge-conflict marker, a pull request whose head lacks a commit of `main` that touches a file a required check reads (`Nitjsefnie-Actions/freshness`), a commit whose scope names a workflow without type `ci`, or a failing `--self-test` of the perf gate. |
| `tests` | `Nitjsefnie-Actions/test-ratchet`: `plan` splits the test files into shards and the `suites` job runs each shard with coverage of `session_parsers` measured, across 3 OSes × Python 3.14 and 3.15; `ci gate`'s `report` job gates the coverage (see Coverage above). The `perf` job, on `ubuntu-24.04` with valgrind, holds each perf workload's instruction count to `.github/perf-budget.json` (see below), uploads the counts as the `perf-counts` artifact once its measure step succeeds, and on a push to `main` that undercuts a budget by more than the tolerance stages the lowered document as the `ratchet-push-perf` artifact. |
| `ratchet push` | Runs when a `ci gate` run on a push to `main` succeeds. When that run staged lowered perf budgets, it commits them onto freshly fetched `main` and pushes it with the `main-push` environment's deploy key; it checks out and runs no repository code. Everything the run staged is dropped, to return with the next push whose measurement clears the record's margin again, when the measured commit is not in `main`'s history, when `main` has since changed any file but the perf budget, `.github/comment-share.json`, `.github/size-baseline.json`, `.github/ci-thresholds.json` and `.github/test-times.json`, when the budget changed in a conflicting way, when the merged budget is not valid JSON, when `main` changed the budget's `python`, or when `main` moved before the push landed. A perf document that is not a pure lowering of `main`'s fails the run and pushes nothing. |
| `test-ratchet comment` | Runs when a `ci gate` run completes. For a pull request from a fork or from Dependabot, whose own run cannot comment, it runs test-ratchet's `report` on that run's artifacts and writes the coverage comment; it checks out the default branch and runs nothing from the pull request. |
| `lint` / `types` | pylint + pycodestyle, and pyright. |
| `codeql` | Security analysis of Python and of the workflow files (`python` and `actions`), called by `ci gate`. Findings go to the Security tab, never the build. Weekly cron on top of that, because query packs update between pushes: it runs a newly published query on `main` without waiting for the next push. |
| `audit` | `Nitjsefnie-Actions/dependency-audit`: pip-audit over every `requirements*.txt`, each manifest audited alone and resolved to its full transitive tree, retrying only transport and service failures. Runs when `ci gate` calls it and on a **daily** cron: the cron answers "is a version we froze months ago still safe", and that answer changes with no commit here to hang it on. |
| `actionlint` | `actionlint` (the `Nitjsefnie-OSC` 1.7.12-queue.3 build) + `zizmor` over the workflow YAML. A broken workflow does not go red, it silently stops running. |
| `secrets` | `Nitjsefnie-Actions/secret-scan`: gitleaks over the working tree and the whole git history. Called by `ci gate` on every pull request and push to `main`, and daily at 05:26 UTC. |
| `comment share` | `Nitjsefnie-Actions/comment-ratchet`: gates the comment share of each tracked source file against a 15% target; records in `.github/comment-share.json` only tighten, and a push to `main` commits them. |
| `size baseline` | `Nitjsefnie-Actions/size-ratchet`: gates each file's line count with a per-file ratchet that only tightens, and the `tests/` tree's total; records in `.github/size-baseline.json`, committed by a push to `main`. |
| `pr gate` | `Nitjsefnie-Actions/pr-gate`: checks a pull request's description against `.github/PULL_REQUEST_TEMPLATE.md` and its assigned issues, and its commits for Conventional Commits subjects and author attribution. |
| `pin test screen` | `Nitjsefnie-Actions/pin-guard`: screens a pull request's test files for assertions that pin a dependency and reports them as review comments. |
| `claim` | `Nitjsefnie-Actions/claim`: a `/claim` comment takes an issue, `/unclaim` or `/release` drops it; claims are capped per repository role and expire after 7 days idle. |
| `scorecard` | OpenSSF Scorecard on the default branch, weekly (Saturday 02:23 UTC) and on demand, with the result published to code scanning. A trend signal, not a gate. |
| `tag` | Watches `session_parsers/__init__.py`. When `__version__` changes on `main` to a version whose tag `v<version>` does not exist yet, it waits for `ci gate`'s `aggregate` to be reported and for every check on that commit, `aggregate` included, to end `success`, `skipped` or `neutral`, then pushes `v<version>` and starts `release`. It waits up to 5 hours; a failed check stops it at once, but a job GitHub cancelled because no runner took it does not, and the log names the `gh run rerun` command that runs it again. A push that leaves the version on an existing tag ends it green with nothing done when that tag has a release, and fails when it has none; a manual run against an existing tag fails. A manual run without `sha` takes the newest commit that `ci gate` ran on for a push, since a commit of ratchet records has no run. |
| `release` | Fires on that tag. A read-only `build` job builds the wheel reproducibly (pinned `setuptools`, `SOURCE_DATE_EPOCH` from the tagged commit, git's file modes on tracked files whatever the umask, and any `build/` and egg-info removed first, so the build step's commands on a checkout of the tag with Python 3.15 give the published hash) and writes `SHA256SUMS`; a `publish` job, the only one holding write access, runs no repository code: it checks the wheel against `SHA256SUMS` and publishes both. A release that already has assets is refused unless dispatched with `replace: true`, and a published immutable release is refused either way, since GitHub takes no asset on it. |

CI choices that differ from the other repositories:

- `actionlint.yml` has no push or pull request trigger of its own: `ci gate`
  calls it on both when a workflow or `.github/dependabot.yml` changed, and
  `aggregate` judges its result.
- `types.yml` runs pyright directly rather than through
  `Nitjsefnie-Actions/type-ratchet`: any pyright error fails the job, so there
  is no error count to lower.
- The freshness check is a step of `ci gate`'s `aggregate` job, not of
  `lint.yml`: `aggregate` is the check that can be required, and it also runs
  on the documentation-only changes that skip `lint`.

**Speed is gated by instructions retired, never by time.** The `tests`
leg's `perf` job runs each workload `.github/scripts/perf_workloads.py`
lists (`parse-session`, `parse-wire`, `parse-codex` and `parse-pi` with
`--stats`, each on a seeded synthetic transcript of at least 256 KiB in
its own format) in a process of its own under valgrind's callgrind on
the hosted `ubuntu-24.04` runner. A workload's count is its `Ir` at
`--repeat 3` minus its `Ir` at `--repeat 0`, so start-up, imports and
fixture generation never count. `.github/scripts/perf_gate.py` fails the
job when a count is above its budget in `.github/perf-budget.json` times
one plus the recorded tolerance, when a budgeted workload is missing or
failed to measure, when a measured one has no budget, when the run's
Python is not the one the budget records, or when a budget rose without
a declaration. On a push to `main` it lowers each budget its count
undercut by more than the tolerance, for `ratchet push` to commit, and it
never raises one. Every value comes from the CI runner's measurement,
never a local run: the check's step summary prints the budget
re-recorded from the run's counts. A raise (a workload's value up, a
workload added, `tolerance` up, `python` changed) passes only when, for
each raised value, a commit in the judged range that changes
`.github/perf-budget.json` and no other file carries exactly the line
`Budget-Raise: .github/perf-budget.json <key> <from> -> <to>` (`<key>`
is `workloads.<name>`, `tolerance` or `python`; `<from>` is `none` for
an added workload), and the range also holds a `feat` commit (`feat:` or
`feat(<scope>):`, either with `!`). A pull request is judged from its
merge base to its own head, a push from the previous tip of `main`; a
base with no budget skips the raise check.

**Releasing = bumping `__version__`.** `tag` creates the tag, `release`
publishes from it. Nothing bumps the version automatically: deciding
patch-vs-minor is a judgement about what changed.

**Actions are hash-pinned**, with the version in a trailing comment. Do
not "tidy" one back to `@v4`: a tag is a moving pointer, and these jobs
run with a repository token. Dependabot keeps the hashes current.

**`.gitignore` is deny-by-default**: `*` first, then each shipped path
named back. `build/`, `dist/` and `*.egg-info/` need no rules at all now —
they are simply never named back. A new file of an unlisted type is
invisible to git and will NOT appear in `git status`;
`git check-ignore -v <path>` names the rule hiding it. Never "fix" it by
loosening the leading `*`.
