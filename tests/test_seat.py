"""The seat script against recorded cases.

Each tests/cases/<name>/expected/ was recorded from the inline program in
review.yml before it moved to seat/seat.py (unified-ai-review#17), so a pass means
the script sends byte-identical request bodies and writes the same outputs,
exit codes and log lines. Run: python3 -m unittest discover -s tests
"""

import os
import unittest

import run_case

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROGRAM = os.path.join(ROOT, "seat", "seat.py")
CASES = os.path.join(ROOT, "tests", "cases")


class RecordedCases(unittest.TestCase):
    def test_cases_exist(self):
        self.assertTrue(sorted(os.listdir(CASES)))

    def test_every_case_matches_its_recording(self):
        for name in sorted(os.listdir(CASES)):
            case = os.path.join(CASES, name)
            with self.subTest(case=name):
                got = run_case.run(PROGRAM, case)
                self.assertNotIn("stderr", got, got.get("stderr"))
                want = run_case.expected(case)
                for output in run_case.OUTPUTS:
                    self.assertEqual(got[output], want[output], f"{name}: {output}")


if __name__ == "__main__":
    unittest.main()
