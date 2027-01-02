"""The `tag` workflow's wait for the other checks of a commit, run against a fake GitHub."""
import json
import os
import re
import shutil
import subprocess
import textwrap
from pathlib import Path

import _util
import pytest

pytestmark = pytest.mark.skipif(os.name != "posix" or not shutil.which("bash") or not shutil.which("jq"), reason="the Ubuntu steps need POSIX bash and jq")
TAG = Path(_util.SCRIPTS).parent / ".github" / "workflows" / "tag.yml"

# GitHub as the wait step sees it: line N of `polls` answers poll N, and each sleep is an hour on bash's own clock.
FAKES = r"""poll=1
sleep() { SECONDS=$((poll * 3600)); poll=$((poll + 1)); [ "$poll" -le "$POLLS" ] || exit 9; }
git() { echo f00d; }
gh() { case "$*" in *check-runs*) sed -n "${poll}p" polls ;; */actions/jobs/5*) echo "$JOB" ;; */actions/runs/7*) echo "$RUN" ;; esac | jq -r "${@: -1}"; }
"""


def check(name, conclusion, job):
    return {"name": name, "status": "completed" if conclusion else "queued", "conclusion": conclusion, "html_url": f"https://github.com/o/r/actions/runs/7/job/{job}"}


def script_of(step):
    return textwrap.dedent(re.search(r"run: \|\n((?: {10}.*\n|\n)+)", TAG.read_text(encoding="utf-8").split(f"- name: {step}", 1)[1])[1])


def test_a_manual_run_takes_the_newest_commit_ci_gate_ran_on_for_a_push(tmp):
    gh = 'gh() { [[ " $* " == *" branch=main "*" event=push "* ]] && jq -r "${@: -1}" <<< "$RUNS"; }\n'
    for given, runs, sha in (("", [{"head_sha": "gated"}], "gated"), ("", [], "tip"), ("asked", [{"head_sha": "gated"}], "asked")):
        env = {**os.environ, "SESSION_PARSERS_REPO": "o/r", "SESSION_PARSERS_SHA": given, "GITHUB_SHA": "tip", "GITHUB_REF_NAME": "main",
               "GITHUB_OUTPUT": str(Path(tmp, sha)), "RUNS": json.dumps({"workflow_runs": runs})}
        subprocess.run(["bash", "-e", "-c", gh + script_of("Pick the commit")], env=env, timeout=30, check=True)
        assert Path(tmp, sha).read_text(encoding="utf-8") == f"sha={sha}\n"


def test_the_wait_outlasts_a_job_no_runner_took_but_no_real_failure(tmp):
    cell, fold, idle = check("cell", "cancelled", 5), check("aggregate", "failure", 6), {"runner_name": "", "steps": []}
    again, green = [check("cell", None, 8)], [check("cell", "success", 8), check("aggregate", "success", 9)]
    for job, run, polls, code in (  # 9: still waiting after the last poll
            (idle, "failure", [[cell, fold], again, again, again, green], 0), (idle, "failure", [[cell, fold]], 9),
            (idle, "failure", [[cell, fold, check("lint", "failure", 10)]], 1), (idle, "failure", [[check("lint", "failure", 10), *again]], 1),
            (idle, "cancelled", [[cell, fold]], 1), ({**idle, "runner_name": "hosted"}, "failure", [[cell, fold]], 1), (idle, "failure", [[fold]], 1)):
        Path(tmp, "polls").write_text("".join(json.dumps({"check_runs": rows}) + "\n" for rows in polls), encoding="utf-8")
        env = {**os.environ, "SESSION_PARSERS_REPO": "o/r", "SESSION_PARSERS_SHA": "f00d", "POLLS": str(len(polls)), "JOB": json.dumps(job), "RUN": json.dumps({"conclusion": run})}
        done = subprocess.run(["bash", "-e", "-c", FAKES + script_of("Wait for the other ")], cwd=tmp, env=env, capture_output=True, text=True, timeout=30, check=False)
        assert done.returncode == code, (run, polls, done.stdout, done.stderr)
        assert code != 9 or "gh run rerun 7 --failed --repo o/r" in done.stdout, done.stdout
