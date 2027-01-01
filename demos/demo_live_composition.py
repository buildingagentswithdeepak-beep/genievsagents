"""Act 3 — live composition demo (SPEC §9 mode `live-local`, §14 live smoke).

Requires env vars: DATABRICKS_HOST, DATABRICKS_TOKEN, GENIE_SPACE_ID.
Exits with instructions when they are missing (SPEC §11: never hardcoded).

    verify\\.venv\\Scripts\\python.exe demos\\demo_live_composition.py --smoke

--smoke sends one question and asserts a non-empty query_result and a stable
conversation_id across two turns (SPEC §14).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

REQUIRED_ENV = ("DATABRICKS_HOST", "DATABRICKS_TOKEN", "GENIE_SPACE_ID")


def _check_env() -> None:
    missing = [k for k in REQUIRED_ENV if not os.environ.get(k)]
    if missing:
        print("Missing environment variables: " + ", ".join(missing))
        print("Set them in your terminal (never in code), then re-run. Example (PowerShell):")
        print('  $env:DATABRICKS_HOST = "https://<your-workspace>.azuredatabricks.net"')
        print('  $env:DATABRICKS_TOKEN = "<token from your terminal prompt>"')
        print('  $env:GENIE_SPACE_ID = "<space id>"')
        sys.exit(2)


def main() -> int:
    _check_env()

    from databricks.sdk import WorkspaceClient
    from databricks_langchain import ChatDatabricks, GenieAgent
    from langchain_core.messages import HumanMessage

    from composition import build_graph, last_message_processor, run_turn
    from ops_agent import build_genie_ops_action
    from ops_fakes import FakeTools

    client = WorkspaceClient()
    genie = GenieAgent(
        genie_space_id=os.environ["GENIE_SPACE_ID"],
        genie_agent_name="SalesGenie",
        include_context=True,
        message_processor=last_message_processor,  # SPEC §4.3: latest question only
        client=client,
    )
    # Default endpoint: llama-3-3-70b was deprecated by Databricks (observed Dec 30, 2026).
    supervisor_llm = ChatDatabricks(endpoint=os.environ.get("SUPERVISOR_ENDPOINT", "databricks-llama-4-maverick"))

    tools = FakeTools()  # Slack/Jira stay fake: this trial has no MCP connections (SPEC §9)
    app, _ = build_graph(genie, supervisor_llm, build_genie_ops_action(tools))
    thread = "live-smoke-1"

    out1 = run_turn(app, thread, "What was EMEA revenue last quarter, by region?")
    result1 = next((m.content for m in reversed(out1["messages"]) if getattr(m, "name", None) == "query_result"), "")
    assert str(result1).strip(), "empty query_result: Genie returned no data"
    cid1 = out1["conversation_id"]
    assert cid1, "missing conversation_id after turn 1"

    out2 = run_turn(app, thread, "Break that down by month.")
    assert out2["conversation_id"] == cid1, f"conversation_id changed: {cid1} -> {out2['conversation_id']}"

    out3 = run_turn(app, thread, "What was EMEA revenue last quarter, by region?")
    assert out3["conversation_id"] == cid1, "conversation_id changed on regional re-ask"

    out4 = run_turn(app, thread, "Below target, file the ticket.")
    assert out4["route"] == "ops_tools", f"supervisor routed to {out4.get('route')!r}, expected ops_tools"
    ops = next((m.content for m in reversed(out4["messages"]) if getattr(m, "name", None) == "ops_tools"), "")
    latest_genie = next((m.content for m in reversed(out4["messages"]) if getattr(m, "name", None) == "query_result"), "")
    print("OPS STEP READS (latest query_result, verbatim):")
    print(repr(latest_genie))
    assert "as reported by Genie" in ops, ops
    assert "BELOW target" in ops or "on or above target" in ops, ops
    assert "NO_DATA" not in ops and "no verified" not in ops.lower(), ops
    print(f"OPS STEP: {ops}")

    print(f"LIVE SMOKE PASS: conversation_id={cid1} stable across Genie turns; "
          f"query_result non-empty; supervisor routed the ops turn to ops_tools; "
          f"OpsAgent ran on the latest regional Genie result.")
    return 0


if __name__ == "__main__":
    if "--smoke" not in sys.argv:
        print("Pass --smoke to run the live smoke test.")
        sys.exit(2)
    sys.exit(main())
