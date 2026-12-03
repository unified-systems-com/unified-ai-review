"""Run a seat program against recorded vendor responses, with no network.

Usage: python3 -I tests/vendor_stub.py <seat program> <plan.json> <request log>

The plan is a JSON list, one entry per HTTP attempt, each one of:
  {"status": 200, "body": {...}}        a vendor response
  {"http_error": 429, "body": "..."}    an HTTP error with that body
  {"exception": "TimeoutError"}         a transport failure
Every request the program makes is appended to the log as one JSON line holding the
URL and the exact request body, so a test can compare bodies byte for byte. Sleeps
are skipped. The program runs as __main__ in the current directory, as in the job.
"""

import io
import json
import runpy
import sys
import time
import urllib.error
import urllib.request

program, plan_path, log_path = sys.argv[1:4]
with open(plan_path, encoding="utf-8") as f:
    plan = json.load(f)


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _urlopen(req, timeout=None):
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(json.dumps({"url": req.full_url, "body": req.data.decode("utf-8")}) + "\n")
    if not plan:
        raise AssertionError("seat made more requests than the plan holds")
    step = plan.pop(0)
    if "exception" in step:
        raise {"TimeoutError": TimeoutError, "OSError": OSError}[step["exception"]]("stubbed")
    if "http_error" in step:
        body = io.BytesIO(step["body"].encode("utf-8"))
        raise urllib.error.HTTPError(req.full_url, step["http_error"], "stubbed", {}, body)
    return _Response(json.dumps(step["body"]).encode("utf-8"))


urllib.request.urlopen = _urlopen
time.sleep = lambda _s: None
sys.argv = [program]
runpy.run_path(program, run_name="__main__")
