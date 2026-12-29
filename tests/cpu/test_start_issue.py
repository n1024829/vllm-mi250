"""Exercise issue assignment without credentials or a live GitHub repository."""

import json
import unittest
from unittest.mock import call, patch

from scripts.start_issue import start

ISSUE = "repos/{owner}/{repo}/issues/42"
VIEW = call(["gh", "api", ISSUE])
CLAIM = call(["gh", "api", f"{ISSUE}/assignees", "--method", "POST", "--raw-field", "assignees[]=dev"])


def issue(*owners, **fields):
    return json.dumps({"state": "open", "assignees": [{"login": name} for name in owners], **fields})


class TestStartIssue(unittest.TestCase):
    def setUp(self):
        self.gh = self.enterContext(patch("subprocess.check_output"))

    def replies(self, *responses):
        self.gh.side_effect = [json.dumps({"login": "dev"}), *responses]

    def test_start_adds_self_and_reads_back(self):
        self.replies(issue(), issue("dev"), issue("dev"))
        start(42)
        self.assertEqual(self.gh.call_args_list, [call(["gh", "api", "user"]), VIEW, CLAIM, VIEW])

    def test_resume_does_not_write(self):
        self.replies(issue("dev"))
        start(42)
        self.assertEqual(self.gh.call_args_list[1:], [VIEW])

    def test_rejects_closed_pr_or_existing_claim_without_writing(self):
        for current in [issue(state="closed"), issue(pull_request={}), issue("other"), issue("other", "dev")]:
            with self.subTest(current=current):
                self.gh.reset_mock()
                self.replies(current)
                with self.assertRaises(SystemExit):
                    start(42)
                self.assertEqual(self.gh.call_args_list[1:], [VIEW])

    def test_stops_if_unconfirmed_closed_or_contested_after_write(self):
        for latest in [issue(), issue("dev", state="closed"), issue("other", "dev"), issue("other")]:
            with self.subTest(latest=latest):
                self.gh.reset_mock()
                self.replies(issue(), issue("dev"), latest)
                with self.assertRaises(SystemExit):
                    start(42)
                self.assertEqual(self.gh.call_args_list[1:], [VIEW, CLAIM, VIEW])
