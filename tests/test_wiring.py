"""Tests for the Genie -> OpsAgent wiring (SPEC §4.2, §4.3, §13; DEVIATIONS D17).

Run from repo root:
    verify\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "demos"))

from composition import build_graph, last_message_processor, run_turn  # noqa: E402
from offline_fakes import FAKE_RESULT, FakeGenieRunnable, FakeSupervisorLLM  # noqa: E402
from ops_agent import (  # noqa: E402
    NO_DATA_MESSAGE,
    build_genie_ops_action,
    parse_genie_revenue,
)
from ops_fakes import FakeTools  # noqa: E402

TABLE = "| region | revenue |\n|---|---|\n| EMEA | 4.2M |\n| AMER | 9.8M |"


class ParseGenieRevenueTests(unittest.TestCase):
    def test_reads_region_row_in_millions(self):
        self.assertEqual(parse_genie_revenue(TABLE, "EMEA"), 4.2)
        self.assertEqual(parse_genie_revenue(TABLE, "AMER"), 9.8)

    def test_region_match_is_case_insensitive(self):
        self.assertEqual(parse_genie_revenue(TABLE, "emea"), 4.2)

    def test_thousands_and_raw_amounts_are_converted_to_millions(self):
        self.assertAlmostEqual(parse_genie_revenue("| region | revenue |\n|---|---|\n| EMEA | 850K |", "EMEA"), 0.85)
        self.assertAlmostEqual(parse_genie_revenue("| region | revenue |\n|---|---|\n| EMEA | 4200000 |", "EMEA"), 4.2)

    def test_missing_region_returns_none_fail_closed(self):
        self.assertIsNone(parse_genie_revenue(TABLE, "APAC"))

    def test_non_numeric_value_returns_none_fail_closed(self):
        self.assertIsNone(parse_genie_revenue("| EMEA | n/a |", "EMEA"))

    def test_empty_or_header_only_text_returns_none(self):
        self.assertIsNone(parse_genie_revenue("", "EMEA"))
        self.assertIsNone(parse_genie_revenue("| region | revenue |\n|---|---|", "EMEA"))


class GenieOpsActionTests(unittest.TestCase):
    def test_below_target_takes_action_using_genie_value(self):
        tools = FakeTools()
        out = build_genie_ops_action(tools)(TABLE)
        self.assertIn("BELOW target", out)
        self.assertEqual(tools.slack_calls, [("EMEA", 4.2)])
        self.assertEqual(len(tools.jira_calls), 1)

    def test_missing_genie_value_takes_no_action(self):
        tools = FakeTools()
        out = build_genie_ops_action(tools)("| AMER | 9.8M |")
        self.assertEqual(out, NO_DATA_MESSAGE)
        self.assertEqual(tools.slack_calls, [])
        self.assertEqual(tools.jira_calls, [])

    def test_above_target_region_takes_no_action(self):
        tools = FakeTools()
        out = build_genie_ops_action(tools, region="AMER")(TABLE)
        self.assertIn("on or above target", out)
        self.assertEqual(tools.jira_calls, [])


class EndToEndWiringTests(unittest.TestCase):
    def _app(self, tools):
        genie = FakeGenieRunnable(message_processor=last_message_processor)
        llm = FakeSupervisorLLM(["sales_genie", "ops_tools"])
        app, _ = build_graph(genie, llm, build_genie_ops_action(tools))
        return app, genie

    def test_ops_step_uses_the_genie_result_from_the_same_thread(self):
        tools = FakeTools()
        app, _ = self._app(tools)
        run_turn(app, "wire-1", "What was EMEA revenue?")
        out = run_turn(app, "wire-1", "File the ticket.")
        ops = [m for m in out["messages"] if getattr(m, "name", None) == "ops_tools"][-1]
        self.assertIn("BELOW target", ops.content)
        self.assertEqual(tools.slack_calls, [("EMEA", 4.2)])
        self.assertIn("4.2", FAKE_RESULT)  # the value the OpsAgent read came from Genie's result

    def test_no_genie_result_in_thread_blocks_ops_tools(self):
        tools = FakeTools()
        genie = FakeGenieRunnable(message_processor=last_message_processor)
        app, _ = build_graph(genie, FakeSupervisorLLM(["ops_tools"]), build_genie_ops_action(tools))
        out = run_turn(app, "wire-2", "File the ticket.")
        self.assertEqual(tools.jira_calls, [])
        self.assertEqual(tools.slack_calls, [])
        self.assertEqual(genie.calls, [])
        self.assertIn("Blocked", out["messages"][-1].content)


if __name__ == "__main__":
    unittest.main()


class LiveGenieTableShapeTests(unittest.TestCase):
    def test_reads_region_when_genie_table_has_index_column(self):
        # Exact shape returned by the live trial room (index column first).
        live = "|    | region   | revenue    |\n|---:|:---------|:-----------|\n|  0 | EMEA     | 2023206.57 |"
        self.assertAlmostEqual(parse_genie_revenue(live, "EMEA"), 2.02320657)

    def test_region_row_without_index_column_still_parses(self):
        self.assertEqual(parse_genie_revenue("| region | revenue |\n|---|---|\n| EMEA | 4.2M |", "EMEA"), 4.2)


class MonthlyBreakdownFailClosedTests(unittest.TestCase):
    def test_monthly_breakdown_with_several_region_rows_fails_closed(self):
        monthly = ("|    | region   | month               | revenue   |\n"
                   "|---:|:---------|:--------------------|:----------|\n"
                   "|  0 | EMEA     | 2026-07-01 00:00:00 | 696835.73 |\n"
                   "|  1 | EMEA     | 2026-08-01 00:00:00 | 701981.60 |\n"
                   "|  2 | EMEA     | 2026-09-01 00:00:00 | 624389.24 |")
        self.assertIsNone(parse_genie_revenue(monthly, "EMEA"))

    def test_revenue_read_by_header_not_position(self):
        t = "| revenue | region |\n|---|---|\n| 4.2M | EMEA |"
        self.assertEqual(parse_genie_revenue(t, "EMEA"), 4.2)
