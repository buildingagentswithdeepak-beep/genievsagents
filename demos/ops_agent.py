"""Act 2 — OpsAgent workflow (SPEC §4.2, §6.2, §13).

Workflow: "check EMEA revenue; if below target, draft a Slack summary and file a Jira ticket."
Graph: START -> check_revenue -> (below_target ? draft_slack -> create_jira : END) -> END.

Tools are injected so the same graph runs offline (fakes) and live (UC functions + MCP).
Fail-closed (SPEC §13): tool actions fire only when check_revenue produced a numeric value.
MCP failure degrades to a text fallback instead of crashing the graph (SPEC §13).
"""
from __future__ import annotations

import re
from typing import Callable, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

EMEA_TARGET_MUSD = 5.0  # SPEC §6.2: "if EMEA revenue is below 5M"
MCP_FALLBACK = "Ticket drafting failed: the Jira connector is unavailable. Escalate manually."
NO_DATA_MESSAGE = "No verified EMEA revenue value; no alert or ticket was created (fail-closed)."


class OpsState(TypedDict, total=False):
    region: str
    quarter: str
    revenue_musd: Optional[float]
    below_target: bool
    slack_draft: str
    jira_ticket: str
    answer: str


def build_ops_graph(
    get_revenue: Callable[[str, str], Optional[float]],
    draft_slack: Callable[[str, float], str],
    create_jira: Callable[[str, str], str],
    target_musd: float = EMEA_TARGET_MUSD,
):
    """Compile the OpsAgent graph. Tools are injected; see module docstring."""

    def check_revenue(state: OpsState) -> dict:
        value = get_revenue(state["region"], state["quarter"])
        if value is None:
            return {"revenue_musd": None, "below_target": False, "answer": NO_DATA_MESSAGE}
        below = value < target_musd
        answer = (
            f"{state['region']} revenue {state['quarter']} is {value:.1f}M "
            f"(target {target_musd:.1f}M): {'BELOW' if below else 'on or above'} target."
        )
        return {"revenue_musd": value, "below_target": below, "answer": answer}

    def draft_slack_node(state: OpsState) -> dict:
        return {"slack_draft": draft_slack(state["region"], state["revenue_musd"])}

    def create_jira_node(state: OpsState) -> dict:
        try:
            ticket = create_jira(state["region"], state["slack_draft"])
        except Exception:  # MCP tool error -> text fallback, graph keeps running
            ticket = MCP_FALLBACK
        return {
            "jira_ticket": ticket,
            "answer": state["answer"] + f" Slack draft ready; ticket: {ticket}",
        }

    def route(state: OpsState) -> str:
        if state.get("revenue_musd") is None:
            return END
        return "draft_slack" if state.get("below_target") else END

    g = StateGraph(OpsState)
    g.add_node("check_revenue", check_revenue)
    g.add_node("draft_slack", draft_slack_node)
    g.add_node("create_jira", create_jira_node)
    g.add_edge(START, "check_revenue")
    g.add_conditional_edges("check_revenue", route, ["draft_slack", END])
    g.add_edge("draft_slack", "create_jira")
    g.add_edge("create_jira", END)
    return g.compile()


_ROW_VALUE_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*([MmKk]?)")


def parse_genie_revenue(table_text: str, region: str) -> Optional[float]:
    """Read the region's revenue from a Genie query_result markdown table, in millions.

    Reads the 'revenue' column by header name (not by position). Requires exactly one row
    for the region; a monthly breakdown (several rows) or a missing/non-numeric value returns
    None (fail-closed). Bare numbers are currency units (confirmed, see DEVIATIONS D21).
    """
    lines = [ln for ln in (table_text or "").splitlines() if ln.strip().startswith("|")]
    if len(lines) < 3:
        return None
    header = [c.strip().lower() for c in lines[0].strip().strip("|").split("|")]
    if "revenue" not in header:
        return None
    rev_idx = header.index("revenue")
    region_idx = next((i for i, c in enumerate(header) if c == "region"), None)
    if region_idx is None:
        return None
    rows = []
    for ln in lines[2:]:  # skip header and the |---| separator
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if len(cells) > max(rev_idx, region_idx) and cells[region_idx].upper() == region.upper():
            rows.append(cells)
    if len(rows) != 1:
        return None  # zero rows: no data; several rows (e.g. monthly): ambiguous -> fail closed
    match = _ROW_VALUE_RE.fullmatch(rows[0][rev_idx].replace(",", "").replace("$", "").strip())
    if not match:
        return None
    value, unit = float(match.group(1)), match.group(2).upper()
    if unit == "M":
        return value
    if unit == "K":
        return value / 1_000
    return value / 1_000_000


def build_genie_ops_action(tools, region: str = "EMEA", target_musd: float = EMEA_TARGET_MUSD):
    """Return ops_action(verified_result: str) -> str for the composition graph.

    The revenue value comes from Genie's verified query_result, not from a separate lookup.
    `tools` must provide draft_slack(region, value) and create_jira(region, summary).
    """

    def ops_action(verified_result: str) -> str:
        value = parse_genie_revenue(verified_result, region)
        app = build_ops_graph(
            lambda r, _q: value if r == region else None,
            tools.draft_slack,
            tools.create_jira,
            target_musd=target_musd,
        )
        return app.invoke({"region": region, "quarter": "as reported by Genie"})["answer"]

    return ops_action
