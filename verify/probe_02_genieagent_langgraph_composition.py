"""Probe 02 — GenieAgent (databricks-langchain) composes into a LangGraph
multi-agent graph: the "your coded agent can CALL your Genie Agent" claim.

Offline: Genie workspace calls are replaced with a fake Genie class via
monkeypatching databricks_langchain.genie.Genie. The supervisor LLM is a fake
chat model. No credentials, no network. Asserts on actual graph output.
"""
import inspect
from importlib.metadata import version

import databricks_langchain.genie as genie_mod
from databricks_ai_bridge.genie import GenieResponse

print("databricks-langchain ==", version("databricks-langchain"))
print("langgraph ==", version("langgraph"))

# ---- 1. Verify the real GenieAgent factory signature (spec §4.3) ----
from databricks_langchain import GenieAgent

sig = inspect.signature(GenieAgent)
params = set(sig.parameters)
for p in ("genie_space_id", "genie_agent_name", "description",
          "include_context", "message_processor", "client", "return_pandas"):
    assert p in params, f"GenieAgent missing param {p}"
# NEGATIVE: no streaming/tools params — it's a RunnableLambda wrapper, not an LLM agent
assert "tools" not in params and "model" not in params

# ---- 2. Monkeypatch the bridge Genie with an offline fake ----
CALL_LOG = []

class FakeGenie:
    """Stands in for databricks_ai_bridge.genie.Genie (same surface the
    GenieAgent wrapper actually uses: .description, .ask_question)."""
    def __init__(self, space_id, client=None, truncate_results=False, return_pandas=False):
        self.space_id = space_id
        self.description = "Sales domain Genie Agent (fake)"

    def ask_question(self, question, conversation_id=None):
        CALL_LOG.append({"question": question, "conversation_id": conversation_id})
        return GenieResponse(
            result="| region | revenue |\n|---|---|\n| EMEA | 4.2M |",
            query="SELECT region, SUM(gross_amount) AS revenue FROM demo.sales.orders GROUP BY region",
            description="Summed gross_amount (synonym: revenue) by region from demo.sales.orders.",
            conversation_id="conv-123",
        )

genie_mod.Genie = FakeGenie  # patch before GenieAgent() constructs it

# ---- 3. Build the GenieAgent node (include_context=True → reasoning + SQL msgs) ----
sales_genie = GenieAgent(
    genie_space_id="space-fake-001",
    genie_agent_name="SalesGenie",
    include_context=True,
)
print("GenieAgent runnable type:", type(sales_genie).__name__)

# ---- 4. Compose into a LangGraph supervisor graph with a fake LLM ----
from typing import Annotated, TypedDict

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages


class State(TypedDict):
    messages: Annotated[list, add_messages]
    conversation_id: str

fake_llm = GenericFakeChatModel(messages=iter(
    [AIMessage(content="ROUTE: sales_genie")] * 5
))

def supervisor(state: State):
    decision = fake_llm.invoke(state["messages"])
    return {"messages": [AIMessage(content=decision.content, name="supervisor")]}

def sales_genie_node(state: State):
    out = sales_genie.invoke({
        "messages": [m for m in state["messages"] if m.name != "supervisor"],
        "conversation_id": state.get("conversation_id") or None,
    })
    return {"messages": out["messages"], "conversation_id": out["conversation_id"]}

g = StateGraph(State)
g.add_node("supervisor", supervisor)
g.add_node("sales_genie", sales_genie_node)
g.add_edge(START, "supervisor")
g.add_edge("supervisor", "sales_genie")
g.add_edge("sales_genie", END)
app = g.compile()

result = app.invoke({
    "messages": [HumanMessage(content="What was EMEA revenue last quarter?")],
    "conversation_id": "",
})

# ---- 5. Assert the composition actually worked ----
assert len(CALL_LOG) == 1, CALL_LOG
assert "EMEA revenue" in CALL_LOG[0]["question"]
# First turn passes conversation_id=None (new Genie conversation)
assert CALL_LOG[0]["conversation_id"] is None

names = [getattr(m, "name", None) for m in result["messages"]]
assert "query_reasoning" in names and "query_sql" in names and "query_result" in names, names

sql_msg = next(m for m in result["messages"] if m.name == "query_sql")
assert "SUM(gross_amount)" in sql_msg.content and "demo.sales.orders" in sql_msg.content
res_msg = next(m for m in result["messages"] if m.name == "query_result")
assert "EMEA" in res_msg.content and "4.2M" in res_msg.content

# conversation_id threaded back into graph state → multi-turn continuity (spec §6 step 7)
assert result["conversation_id"] == "conv-123"

# ---- 6. Multi-turn: second invoke reuses the Genie conversation ----
result2 = app.invoke({
    "messages": result["messages"] + [HumanMessage(content="Break that down by month")],
    "conversation_id": result["conversation_id"],
})
assert CALL_LOG[1]["conversation_id"] == "conv-123", CALL_LOG[1]

print("PROBE 02 PASS: GenieAgent is a RunnableLambda that composes as a LangGraph "
      "node; include_context emits query_reasoning/query_sql/query_result messages; "
      "conversation_id threads through state for multi-turn Genie continuity")
