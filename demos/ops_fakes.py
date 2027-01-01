"""Offline fakes for the Act 2 OpsAgent (SPEC §9 offline mode, §14).

fake_get_revenue mimics a UC function; fake_draft_slack builds a summary;
fake_create_jira mimics an MCP tool and records calls so tests can assert on them.
"""
from __future__ import annotations

from typing import Optional

FAKE_REVENUE_MUSD = {("EMEA", "2026-Q4"): 4.2, ("AMER", "2026-Q4"): 9.8}


class FakeTools:
    def __init__(self, revenue: Optional[dict] = None, jira_error: bool = False):
        self.revenue = FAKE_REVENUE_MUSD if revenue is None else revenue
        self.jira_error = jira_error
        self.slack_calls: list[tuple[str, float]] = []
        self.jira_calls: list[tuple[str, str]] = []

    def get_revenue(self, region: str, quarter: str) -> Optional[float]:
        return self.revenue.get((region, quarter))

    def draft_slack(self, region: str, value: float) -> str:
        self.slack_calls.append((region, value))
        return f"[DRAFT] {region} revenue is {value:.1f}M, below target."

    def create_jira(self, region: str, summary: str) -> str:
        self.jira_calls.append((region, summary))
        if self.jira_error:
            raise ConnectionError("MCP Jira server unreachable")
        return f"OPS-{len(self.jira_calls):04d}"
