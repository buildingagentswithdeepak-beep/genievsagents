"""Offline fakes for the zero-credential demo path (SPEC §9 mode `offline`, §14).

FakeGenieRunnable mirrors the dict contract of databricks_langchain.GenieAgent
(messages + conversation_id, names query_reasoning/query_sql/query_result).
FakeSupervisorLLM emits scripted ROUTE decisions.
"""
from __future__ import annotations

from langchain_core.messages import AIMessage

FAKE_SQL = (
    "SELECT region, SUM(gross_amount) AS revenue FROM workspace.sales.orders GROUP BY region"
)
FAKE_REASONING = "Summed gross_amount (synonym: revenue) by region from workspace.sales.orders."
FAKE_RESULT = "| region | revenue |\n|---|---|\n| EMEA | 4.2M |"
FAKE_CONVERSATION_ID = "conv-123"


class FakeGenieRunnable:
    """Stands in for the GenieAgent runnable. Records every call for assertions."""

    def __init__(self, message_processor, conversation_id: str = FAKE_CONVERSATION_ID):
        # Mirrors GenieAgent: the processor turns chat history into the Genie question.
        self.message_processor = message_processor
        self.conversation_id = conversation_id
        self.calls: list[dict] = []

    def invoke(self, payload: dict) -> dict:
        query = self.message_processor(payload["messages"])
        self.calls.append(
            {
                "question": query,
                "history_len": len(payload["messages"]),
                "conversation_id": payload.get("conversation_id"),
            }
        )
        return {
            "messages": [
                AIMessage(content=FAKE_REASONING, name="query_reasoning"),
                AIMessage(content=FAKE_SQL, name="query_sql"),
                AIMessage(content=FAKE_RESULT, name="query_result"),
            ],
            "conversation_id": self.conversation_id,
        }


class FakeSupervisorLLM:
    """Scripted routing: each call pops the next route, or uses the last one."""

    def __init__(self, routes: list[str]):
        self._routes = list(routes)
        self.calls = 0
        self.received: list[list] = []

    def invoke(self, messages) -> AIMessage:
        self.calls += 1
        self.received.append(list(messages))
        route = self._routes.pop(0) if len(self._routes) > 1 else self._routes[0]
        return AIMessage(content=f"ROUTE: {route}")


def fake_ops_action(verified_result: str) -> str:
    """Offline stand-in for the Act 2 tool chain (Slack draft + Jira ticket)."""
    return (
        "Drafted Slack summary and filed ticket OPS-0001 (offline fake). "
        f"Based on verified result: {verified_result.splitlines()[-1].strip()}"
    )
