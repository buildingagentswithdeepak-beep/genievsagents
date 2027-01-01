"""Video scene: fail-closed demo (script timestamp 6:45-7:10).

Live run (2 Genie turns + 2 supervisor turns). Sequence:
  turn 1: monthly EMEA question  -> latest query_result is a MONTHLY table (no single total)
  turn 2: ops action             -> OpsAgent must refuse (fail-closed), no Slack, no ticket

Requires DATABRICKS_HOST / DATABRICKS_TOKEN / GENIE_SPACE_ID (and optionally
SUPERVISOR_ENDPOINT) in the environment. Slack/Jira are fakes; nothing external is sent.

    verify\\.venv\\Scripts\\python.exe demos\\demo_fail_closed.py --live
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REQUIRED_ENV = ("DATABRICKS_HOST", "DATABRICKS_TOKEN", "GENIE_SPACE_ID")


def main() -> int:
    missing = [k for k in REQUIRED_ENV if not os.environ.get(k)]
    if missing:
        print("Missing environment variables: " + ", ".join(missing))
        return 2

    from databricks.sdk import WorkspaceClient
    from databricks_langchain import ChatDatabricks, GenieAgent

    from composition import build_graph, last_message_processor, run_turn
    from ops_agent import build_genie_ops_action
    from ops_fakes import FakeTools

    genie = GenieAgent(
        genie_space_id=os.environ["GENIE_SPACE_ID"],
        genie_agent_name="SalesGenie",
        include_context=True,
        message_processor=last_message_processor,
        client=WorkspaceClient(),
    )
    supervisor_llm = ChatDatabricks(
        endpoint=os.environ.get("SUPERVISOR_ENDPOINT", "databricks-llama-4-maverick"))
    tools = FakeTools()
    app, _ = build_graph(genie, supervisor_llm, build_genie_ops_action(tools))
    thread = "fail-closed-demo"

    print(">>> Asking Genie for a MONTHLY breakdown (no single EMEA total)...")
    out1 = run_turn(app, thread, "Show EMEA completed revenue by month for last quarter.")
    monthly = next((m.content for m in reversed(out1["messages"])
                    if getattr(m, "name", None) == "query_result"), "")
    print("GENIE RESULT (monthly):")
    print(monthly)

    print("\n>>> Now asking for the action...")
    out2 = run_turn(app, thread, "Below target, file the ticket.")
    ops = next((m.content for m in reversed(out2["messages"])
                if getattr(m, "name", None) == "ops_tools"), "")
    print("OPS PANEL:")
    print(ops)

    assert tools.jira_calls == [] and tools.slack_calls == [], "tools fired — NOT fail-closed!"
    assert "No verified" in ops or "Blocked" in ops, ops
    print("\nFAIL-CLOSED DEMO PASS: monthly table had no single EMEA total; "
          "OpsAgent refused to act. No Slack draft, no ticket.")
    return 0


if __name__ == "__main__":
    if "--live" not in sys.argv:
        print("Pass --live to run (uses trial compute: 2 Genie + 2 supervisor calls).")
        sys.exit(2)
    sys.exit(main())
