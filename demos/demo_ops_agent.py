"""Act 2 — OpsAgent offline demo (SPEC §6.2, zero credentials).

    verify\\.venv\\Scripts\\python.exe demos\\demo_ops_agent.py

Runs two scenarios: EMEA below target (alert + ticket) and AMER above target (no action).
Asserts on output substrings (SPEC §14 demo gate).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ops_agent import build_ops_graph  # noqa: E402
from ops_fakes import FakeTools  # noqa: E402


def run(tools: FakeTools, region: str) -> dict:
    app = build_ops_graph(tools.get_revenue, tools.draft_slack, tools.create_jira)
    return app.invoke({"region": region, "quarter": "2026-Q4"})


def main() -> int:
    tools = FakeTools()
    below = run(tools, "EMEA")
    print("== EMEA 2026-Q4 (below target) ==")
    print(below["answer"])
    print("slack draft:", below["slack_draft"])
    assert "BELOW target" in below["answer"], below["answer"]
    assert len(tools.slack_calls) == 1 and len(tools.jira_calls) == 1
    assert below["jira_ticket"] == "OPS-0001"

    above = run(tools, "AMER")
    print("\n== AMER 2026-Q4 (above target) ==")
    print(above["answer"])
    assert "on or above target" in above["answer"], above["answer"]
    assert len(tools.jira_calls) == 1, "no ticket should be filed for AMER"

    print("\nDEMO OPS PASS: below-target EMEA drafted Slack and filed ticket; "
          "above-target AMER took no action.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
