"""Act 3 — offline composition demo wired to the real OpsAgent (SPEC §6.3, §4.2; DEVIATIONS D17).

Turn 3 runs the OpsAgent, which takes its revenue value from Genie's verified query_result.

    verify\\.venv\\Scripts\\python.exe demos\\demo_offline_composition.py

Asserts on output substrings (SPEC §14 demo gate).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from composition import build_graph, last_message_processor, run_turn  # noqa: E402
from offline_fakes import FakeGenieRunnable, FakeSupervisorLLM  # noqa: E402
from ops_agent import build_genie_ops_action  # noqa: E402
from ops_fakes import FakeTools  # noqa: E402


def _show(label: str, out: dict) -> None:
    print(f"\n== {label} ==")
    for m in out["messages"]:
        name = getattr(m, "name", None) or type(m).__name__
        print(f"[{name}] {str(m.content)[:200]}")
    print(f"conversation_id = {out.get('conversation_id')!r}")


def main() -> int:
    genie = FakeGenieRunnable(message_processor=last_message_processor)
    llm = FakeSupervisorLLM(["sales_genie", "sales_genie", "ops_tools"])
    tools = FakeTools()
    app, _ = build_graph(genie, llm, build_genie_ops_action(tools))
    thread = "demo-offline-1"

    turn1 = run_turn(app, thread, "What was EMEA revenue last quarter?")
    _show("Turn 1: data question", turn1)
    names = [getattr(m, "name", None) for m in turn1["messages"]]
    assert "query_sql" in names and "query_result" in names, names
    assert genie.calls[0]["conversation_id"] is None
    assert turn1["conversation_id"] == "conv-123"

    turn2 = run_turn(app, thread, "Break that down by month.")
    _show("Turn 2: follow-up (same Genie conversation)", turn2)
    assert genie.calls[1]["conversation_id"] == "conv-123"

    turn3 = run_turn(app, thread, "Below target — file the ticket.")
    _show("Turn 3: action step (OpsAgent, revenue from Genie)", turn3)
    ops_msg = [m for m in turn3["messages"] if getattr(m, "name", None) == "ops_tools"][-1]
    assert "BELOW target" in ops_msg.content, ops_msg.content
    assert "OPS-0001" in ops_msg.content, ops_msg.content
    assert tools.slack_calls == [("EMEA", 4.2)], tools.slack_calls
    assert len(tools.jira_calls) == 1

    # Token control (SPEC §4.3/§10): Genie receives only the latest human question.
    assert genie.calls[1]["question"] == "Break that down by month."
    assert genie.calls[1]["history_len"] > 1
    print("\nDEMO OFFLINE PASS: supervisor routed to sales_genie and ops_tools; "
          "conversation_id threaded across turns; OpsAgent took EMEA revenue from Genie's "
          "query_result and filed a ticket.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
