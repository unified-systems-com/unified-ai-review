"""Run one recorded seat case and return what the job would have produced.

A case directory holds env.json (the step's environment), plan.json (recorded vendor
responses, see vendor_stub.py) and inputs/ (the files the seat job downloads:
diff/, ctx/, prompts/). Its expected/ directory holds the outputs to compare against.

    python3 tests/run_case.py --record <program> <case dir>   # (re)write expected/
"""

import json
import os
import shutil
import subprocess  # nosec B404 - runs this interpreter on the stub, test-only
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
STUB = os.path.join(HERE, "vendor_stub.py")
OUTPUTS = ("exit_code", "stdout.txt", "requests.jsonl", "section.md", "verdict.json")


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def run(program, case):
    case = os.path.abspath(case)
    """Run the program over the case in a scratch directory; return {output name: text}."""
    env = json.loads(_read(os.path.join(case, "env.json")))
    with tempfile.TemporaryDirectory() as work:
        shutil.copytree(os.path.join(case, "inputs"), work, dirs_exist_ok=True)
        log = os.path.join(work, "requests.log")
        open(log, "w").close()
        # This interpreter running the stub on a program path the test chose; argument
        # list, no shell. The case env holds only the seat's step variables.
        proc = subprocess.run(  # nosec B603 # nosemgrep
            [sys.executable, "-I", STUB, os.path.abspath(program), os.path.join(case, "plan.json"), log],
            cwd=work, env={"PATH": os.environ.get("PATH", ""), **env},
            capture_output=True, text=True, check=False,
        )
        got = {"exit_code": f"{proc.returncode}\n", "stdout.txt": proc.stdout,
               "requests.jsonl": _read(log)}
        for name in ("section.md", "verdict.json"):
            path = os.path.join(work, "out", name)
            got[name] = _read(path) if os.path.exists(path) else None
        if proc.stderr.strip():
            got["stderr"] = proc.stderr
        return got


def expected(case):
    exp = os.path.join(case, "expected")
    out = {}
    for name in OUTPUTS:
        path = os.path.join(exp, name)
        out[name] = _read(path) if os.path.exists(path) else None
    return out


def record(program, case):
    got = run(program, case)
    if "stderr" in got:
        raise SystemExit(f"{case}: program wrote to stderr:\n{got['stderr']}")
    exp = os.path.join(case, "expected")
    shutil.rmtree(exp, ignore_errors=True)
    os.makedirs(exp)
    for name in OUTPUTS:
        if got[name] is not None:
            with open(os.path.join(exp, name), "w", encoding="utf-8") as f:
                f.write(got[name])


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "--record":
        raise SystemExit(__doc__)
    record(sys.argv[2], sys.argv[3])
