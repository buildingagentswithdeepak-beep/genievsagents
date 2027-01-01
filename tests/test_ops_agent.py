"""Unit tests for the Act 2 OpsAgent graph (SPEC §4.2, §6.2, §13).

Run from repo root:
    verify\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "demos"))

from ops_agent import MCP_FALLBACK, NO_DATA_MESSAGE, build_ops_graph  # noqa: E402
from ops_fakes import FakeTools  # noqa: E402


def _run(tools: FakeTools, region="EMEA", quarter="2026-Q4", target=5.0):
    app = build_ops_graph(tools.get_revenue, tools.draft_slack, tools.create_jira, target_musd=target)
    return app.invoke({"region": region, "quarter": quarter})


class BranchTests(unittest.TestCase):
    def test_below_target_drafts_slack_and_files_ticket(self):
        tools = FakeTools()
        out = _run(tools)
        self.assertTrue(out["below_target"])
        self.assertEqual(tools.slack_calls, [("EMEA", 4.2)])
        self.assertEqual(len(tools.jira_calls), 1)
        self.assertEqual(out["jira_ticket"], "OPS-0001")

    def test_at_or_above_target_takes_no_action(self):
        tools = FakeTools()
        out = _run(tools, region="AMER")
        self.assertFalse(out["below_target"])
        self.assertEqual(tools.slack_calls, [])
        self.assertEqual(tools.jira_calls, [])
        self.assertIn("on or above target", out["answer"])

    def test_exactly_at_target_is_not_below(self):
        tools = FakeTools(revenue={("EMEA", "2026-Q4"): 5.0})
        out = _run(tools)
        self.assertFalse(out["below_target"])
        self.assertEqual(tools.jira_calls, [])

    def test_custom_target_changes_branch(self):
        tools = FakeTools()
        out = _run(tools, target=3.0)  # 4.2 is above 3.0
        self.assertFalse(out["below_target"])
        self.assertEqual(tools.jira_calls, [])


class FailClosedTests(unittest.TestCase):
    def test_missing_revenue_takes_no_action(self):
        tools = FakeTools(revenue={})
        out = _run(tools)
        self.assertIsNone(out["revenue_musd"])
        self.assertEqual(tools.slack_calls, [])
        self.assertEqual(tools.jira_calls, [])
        self.assertEqual(out["answer"], NO_DATA_MESSAGE)

    def test_unknown_region_is_treated_as_no_data(self):
        tools = FakeTools()
        out = _run(tools, region="APAC")
        self.assertEqual(tools.jira_calls, [])
        self.assertEqual(out["answer"], NO_DATA_MESSAGE)


class ContractTests(unittest.TestCase):
    def test_mcp_failure_degrades_to_fallback_text_without_crashing(self):
        tools = FakeTools(jira_error=True)
        out = _run(tools)
        self.assertEqual(out["jira_ticket"], MCP_FALLBACK)
        self.assertIn("ticket", out["answer"].lower())
        self.assertEqual(len(tools.jira_calls), 1)

    def test_slack_draft_is_passed_into_jira_summary(self):
        tools = FakeTools()
        _run(tools)
        region, summary = tools.jira_calls[0]
        self.assertEqual(region, "EMEA")
        self.assertIn("[DRAFT] EMEA revenue is 4.2M", summary)


if __name__ == "__main__":
    unittest.main()
