"""Shared Act 3 composition graph (SPEC §4.3, §4.4, §6.3, §13).

Graph: START -> supervisor -> (sales_genie | ops_tools) -> merge -> END.
One hop per turn. Graph history lives in a MemorySaver checkpointer keyed by
thread_id; the Genie conversation_id lives in graph state so Genie continuity
survives routing.

Dependencies are injected (Genie runnable, supervisor LLM, ops actions) so the
same graph runs offline (fakes) and live (GenieAgent + ChatDatabricks).
"""
from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Annotated, Callable, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

GENIE_TIMEOUT_SECONDS = 120  # SPEC §13: demos override the 20-min default
GENIE_TIMEOUT_MESSAGE = "Genie is still working — try again."
OPS_BLOCKED_MESSAGE = (
    "Blocked: no verified Genie result in this conversation, so no tool action "
    "was taken (fail-closed, SPEC §13)."
)
ROUTES = ("sales_genie", "ops_tools")
_ROUTE_RE = re.compile(r"ROUTE:\s*(sales_genie|ops_tools)")
_OPS_KEYWORDS = ("ticket", "jira", "slack", "alert", "file", "draft")
ROUTING_SYSTEM_PROMPT = (
    "You are a router. Read the user's message and choose exactly one route.\n"
    "- sales_genie: questions answered from governed sales data (revenue, orders, "
    "customers, targets, trends).\n"
    "- ops_tools: requests to take an action (file a ticket, draft or send a Slack "
    "message, raise an alert).\n"
    "Reply with exactly one line in this format and nothing else:\n"
    "ROUTE: sales_genie\n"
    "or\n"
    "ROUTE: ops_tools"
)


class GraphState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    conversation_id: str
    route: str


def last_message_processor(messages: list[BaseMessage]) -> str:
    """Token control (SPEC §4.3, §10): send only the latest human question to Genie,
    never the full chat history (the GenieAgent default concatenates everything)."""
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return str(m.content)
    raise ValueError("no HumanMessage found to send to Genie")


def parse_route(llm_output: str, user_text: str) -> str:
    """Structured route parse with keyword fallback (SPEC §4.4)."""
    match = _ROUTE_RE.search(llm_output or "")
    if match:
        return match.group(1)
    lowered = user_text.lower()
    return "ops_tools" if any(k in lowered for k in _OPS_KEYWORDS) else "sales_genie"


def _content_of(messages: list[BaseMessage], name: str) -> str:
    """Return the LATEST message with this name (a thread can hold several Genie answers)."""
    for m in reversed(messages):
        if getattr(m, "name", None) == name:
            return str(m.content or "")
    return ""


def build_graph(
    genie_runnable: Callable[[dict], dict],
    supervisor_llm,
    ops_action: Callable[[str], str],
    timeout_seconds: float = GENIE_TIMEOUT_SECONDS,
):
    """Compile the supervisor graph. Returns (compiled_app, MemorySaver)."""
    executor = ThreadPoolExecutor(max_workers=1)

    def supervisor(state: GraphState) -> dict:
        user_text = str(state["messages"][-1].content)
        decision = supervisor_llm.invoke(
            [SystemMessage(content=ROUTING_SYSTEM_PROMPT), HumanMessage(content=user_text)]
        )
        route = parse_route(str(decision.content), user_text)
        return {"route": route}

    def sales_genie_node(state: GraphState) -> dict:
        payload = {
            "messages": state["messages"],
            "conversation_id": state.get("conversation_id") or None,
        }
        future = executor.submit(genie_runnable.invoke, payload)
        try:
            out = future.result(timeout=timeout_seconds)
        except FutureTimeout:
            # Thread cannot be killed; we stop waiting. Conversation id is kept.
            return {"messages": [AIMessage(content=GENIE_TIMEOUT_MESSAGE, name="sales_genie")]}
        new_msgs = out["messages"]
        result_text = _content_of(new_msgs, "query_result").strip()
        if not result_text:
            # Genie asked a clarifying question or returned nothing: surface it, do not fabricate.
            reasoning = _content_of(new_msgs, "query_reasoning").strip()
            text = reasoning or "Genie returned no result. Please rephrase the question."
            new_msgs = list(new_msgs) + [AIMessage(content=text, name="sales_genie_clarification")]
        return {
            "messages": new_msgs,
            "conversation_id": out.get("conversation_id") or state.get("conversation_id", ""),
        }

    def ops_tools_node(state: GraphState) -> dict:
        # Fail-closed gate (SPEC §13): tool actions require a non-empty Genie query_result
        # produced in this thread.
        verified = _content_of(state["messages"], "query_result").strip()
        if not verified:
            return {"messages": [AIMessage(content=OPS_BLOCKED_MESSAGE, name="ops_tools")]}
        return {"messages": [AIMessage(content=ops_action(verified), name="ops_tools")]}

    def merge(state: GraphState) -> dict:
        return {}

    def route_after_supervisor(state: GraphState) -> str:
        return state["route"] if state["route"] in ROUTES else "sales_genie"

    graph = StateGraph(GraphState)
    graph.add_node("supervisor", supervisor)
    graph.add_node("sales_genie", sales_genie_node)
    graph.add_node("ops_tools", ops_tools_node)
    graph.add_node("merge", merge)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", route_after_supervisor, list(ROUTES))
    graph.add_edge("sales_genie", "merge")
    graph.add_edge("ops_tools", "merge")
    graph.add_edge("merge", END)
    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer), checkpointer


def run_turn(app, thread_id: str, text: str) -> dict:
    """Send one user turn on a thread. History is held by the checkpointer, so only
    the new message is passed in."""
    return app.invoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread_id}},
    )
