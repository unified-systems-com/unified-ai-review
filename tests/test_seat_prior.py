"""Which replies a re-review carries forward (unified-ai-review#49, maintainer ruling "b")."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "seat"))
import seat  # noqa: E402

FINDINGS = (
    "1. **Medium — An offline read failure is treated as a cache miss.** `tap/preboot.py:659`\n"
    "   > the read returns None on OSError and the caller installs from the network\n"
    "2. **Low — The doc names the old flag.** `docs/x.md:12`\n"
)


def reply(body):
    return {"login": "m", "association": "OWNER", "created_at": "t", "kind": "issue comment", "body": body}


class RepliesAbout(unittest.TestCase):
    def test_an_off_topic_reply_is_dropped_however_long(self):
        off = reply("The deploy window moves to Thursday. " + "We also rotate the runners this quarter. " * 500)
        self.assertEqual(seat.replies_about(FINDINGS, [off]), [])

    def test_a_reply_that_paraphrases_a_title_is_kept(self):
        on = reply("Round 1 answers. Medium (cache miss): fixed in 2222222, the read now raises.")
        self.assertEqual(seat.replies_about(FINDINGS, [on]), [on])

    def test_a_reply_that_quotes_a_finding_is_kept(self):
        quoting = reply("> the read returns None on OSError and the caller installs from the network\nIntended.")
        self.assertEqual(seat.replies_about(FINDINGS, [quoting]), [quoting])

    def test_stopwords_alone_do_not_make_a_reply_relevant(self):
        vague = reply("This is the one that was done for all of the old ones.")
        self.assertEqual(seat.replies_about(FINDINGS, [vague]), [])


if __name__ == "__main__":
    unittest.main()
