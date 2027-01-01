"""Unit tests for the composition graph (SPEC §4.3, §4.4, §5, §6.3, §13, §14).

Stdlib unittest only (pytest is not installable through the corporate proxy).
Run from repo root:
    verify\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import os
import sys
import time
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "demos"))

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

from composition import (  # noqa: E402
    GENIE_TIMEOUT_MESSAGE,
    OPS_BLOCKED_MESSAGE,
    build_graph,
    last_message_processor,
    parse_route,
    run_turn,
)
from offline_fakes import FakeGenieRunnable, FakeSupervisorLLM, fake_ops_action  # noqa: E402


class LastMessageProcessorTests(unittest.TestCase):
    def test_returns_latest_human_question_only(self):
        msgs = [
            HumanMessage("first"),
            AIMessage("answer", name="query_result"),
            HumanMessage("second"),
        ]
        self.assertEqual(last_message_processor(msgs), "second")

    def test_raises_when_no_human_message(self):
        with self.assertRaises(ValueError):
            last_message_processor([AIMessage("orphan")])


class ParseRouteTests(unittest.TestCase):
    def test_parses_structured_route(self):
        self.assertEqual(parse_route("ROUTE: ops_tools", "anything"), "ops_tools")

    def test_keyword_fallback_when_output_unparseable(self):
        self.assertEqual(parse_route("garbled", "please file a ticket"), "ops_tools")

    def test_defaults_to_sales_genie_for_data_question(self):
        self.assertEqual(parse_route("", "What was EMEA revenue?"), "sales_genie")


class RoutingPromptTests(unittest.TestCase):
    def test_supervisor_sends_routing_system_prompt_before_user_text(self):
        from langchain_core.messages import SystemMessage

        from composition import ROUTING_SYSTEM_PROMPT

        llm = FakeSupervisorLLM(["sales_genie"])
        app, _ = build_graph(
            FakeGenieRunnable(message_processor=last_message_processor), llm, fake_ops_action
        )
        run_turn(app, "t-prompt", "What was EMEA revenue?")
        sent = llm.received[0]
        self.assertIsInstance(sent[0], SystemMessage)
        self.assertEqual(sent[0].content, ROUTING_SYSTEM_PROMPT)
        self.assertIn("ROUTE: sales_genie", ROUTING_SYSTEM_PROMPT)
        self.assertIn("ROUTE: ops_tools", ROUTING_SYSTEM_PROMPT)
        self.assertEqual(sent[1].content, "What was EMEA revenue?")


class CompositionGraphTests(unittest.TestCase):
    def _app(self, routes, genie=None, ops=fake_ops_action, timeout=5):
        genie = genie or FakeGenieRunnable(message_processor=last_message_processor)
        app, _ = build_graph(genie, FakeSupervisorLLM(routes), ops, timeout_seconds=timeout)
        return app, genie

    def test_data_question_routes_to_genie_and_emits_context_messages(self):
        app, genie = self._app(["sales_genie"])
        out = run_turn(app, "t1", "What was EMEA revenue last quarter?")
        names = [getattr(m, "name", None) for m in out["messages"]]
        self.assertIn("query_reasoning", names)
        self.assertIn("query_sql", names)
        self.assertIn("query_result", names)
        self.assertEqual(len(genie.calls), 1)

    def test_first_turn_sends_no_conversation_id_and_stores_returned_id(self):
        app, genie = self._app(["sales_genie"])
        out = run_turn(app, "t1", "What was EMEA revenue?")
        self.assertIsNone(genie.calls[0]["conversation_id"])
        self.assertEqual(out["conversation_id"], "conv-123")

    def test_second_turn_reuses_conversation_id(self):
        app, genie = self._app(["sales_genie", "sales_genie"])
        run_turn(app, "t1", "What was EMEA revenue?")
        run_turn(app, "t1", "Break that down by month.")
        self.assertEqual(genie.calls[1]["conversation_id"], "conv-123")

    def test_genie_receives_only_latest_question_not_full_history(self):
        app, genie = self._app(["sales_genie", "sales_genie"])
        run_turn(app, "t1", "What was EMEA revenue?")
        run_turn(app, "t1", "Break that down by month.")
        self.assertEqual(genie.calls[1]["question"], "Break that down by month.")
        self.assertGreater(genie.calls[1]["history_len"], 1)

    def test_ops_tool_fires_after_verified_genie_result(self):
        app, _ = self._app(["sales_genie", "ops_tools"])
        run_turn(app, "t1", "What was EMEA revenue?")
        out = run_turn(app, "t1", "Below target, file the ticket.")
        ops = [m for m in out["messages"] if getattr(m, "name", None) == "ops_tools"]
        self.assertTrue(ops)
        self.assertIn("filed ticket", ops[-1].content)

    def test_ops_tool_blocked_when_no_verified_genie_result_fail_closed(self):
        called = []

        def spy_ops(text):
            called.append(text)
            return "should not run"

        app, _ = self._app(["ops_tools"], ops=spy_ops)
        out = run_turn(app, "t-empty", "File the ticket now.")
        self.assertEqual(called, [])
        ops = [m for m in out["messages"] if getattr(m, "name", None) == "ops_tools"]
        self.assertEqual(ops[-1].content, OPS_BLOCKED_MESSAGE)

    def test_empty_genie_result_surfaces_clarification_and_does_not_fabricate(self):
        class EmptyGenie(FakeGenieRunnable):
            def invoke(self, payload):
                out = super().invoke(payload)
                out["messages"] = [
                    AIMessage(content="Which region do you mean?", name="query_reasoning"),
                    AIMessage(content="", name="query_sql"),
                    AIMessage(content="", name="query_result"),
                ]
                return out

        app, _ = self._app(["sales_genie"], genie=EmptyGenie(message_processor=last_message_processor))
        out = run_turn(app, "t-clar", "Revenue?")
        clar = [m for m in out["messages"] if getattr(m, "name", None) == "sales_genie_clarification"]
        self.assertEqual(clar[-1].content, "Which region do you mean?")

    def test_genie_timeout_returns_retry_message_without_hanging(self):
        class SlowGenie(FakeGenieRunnable):
            def invoke(self, payload):
                time.sleep(2)
                return super().invoke(payload)

        app, _ = self._app(
            ["sales_genie"],
            genie=SlowGenie(message_processor=last_message_processor),
            timeout=0.2,
        )
        start = time.monotonic()
        out = run_turn(app, "t-timeout", "Revenue?")
        self.assertLess(time.monotonic() - start, 1.5)
        self.assertEqual(out["messages"][-1].content, GENIE_TIMEOUT_MESSAGE)

    def test_separate_threads_have_isolated_history(self):
        app, _ = self._app(["sales_genie", "sales_genie"])
        run_turn(app, "thread-A", "What was EMEA revenue?")
        out_b = run_turn(app, "thread-B", "Break that down by month.")
        human_texts = [m.content for m in out_b["messages"] if isinstance(m, HumanMessage)]
        self.assertEqual(human_texts, ["Break that down by month."])


if __name__ == "__main__":
    unittest.main()


class LatestResultTests(unittest.TestCase):
    def test_ops_step_reads_latest_genie_result_not_first(self):
        from composition import _content_of
        msgs = [
            AIMessage(content="OLD 1.0M", name="query_result"),
            AIMessage(content="NEW 4.2M", name="query_result"),
        ]
        self.assertEqual(_content_of(msgs, "query_result"), "NEW 4.2M")

    def test_ops_gate_uses_latest_turn_after_two_genie_answers(self):
        from ops_agent import build_genie_ops_action
        from ops_fakes import FakeTools
        tools = FakeTools()
        genie = FakeGenieRunnable(message_processor=last_message_processor)
        app, _ = build_graph(genie, FakeSupervisorLLM(["sales_genie", "sales_genie", "ops_tools"]),
                             build_genie_ops_action(tools))
        run_turn(app, "latest-1", "What was EMEA revenue by region?")
        run_turn(app, "latest-1", "Break that down by month.")
        out = run_turn(app, "latest-1", "File the ticket.")
        ops = [m for m in out["messages"] if getattr(m, "name", None) == "ops_tools"][-1]
        self.assertIn("BELOW target", ops.content)
