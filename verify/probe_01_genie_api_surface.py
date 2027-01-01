"""Probe 01 — Genie Conversation API surface in databricks-sdk (runtime-verified).

Asserts the exact SDK methods the spec cites exist with the claimed signatures.
Offline: pure introspection, no workspace, no network.
"""
import inspect

from databricks.sdk.service import dashboards
from importlib.metadata import version

v = version("databricks-sdk")
print(f"databricks-sdk == {v}")

G = dashboards.GenieAPI

# -- Conversation lifecycle methods the spec's §8 cites --
for name in (
    "start_conversation",
    "start_conversation_and_wait",
    "create_message",
    "create_message_and_wait",
    "get_message",
    "get_message_attachment_query_result",
    "execute_message_attachment_query",
    "list_spaces",
    "get_space",
    "send_message_feedback",
):
    assert hasattr(G, name), f"GenieAPI.{name} MISSING"

sig = inspect.signature(G.start_conversation)
params = list(sig.parameters)
assert params[:3] == ["self", "space_id", "content"], params
assert "enable_visualization" in params

sig2 = inspect.signature(G.create_message)
assert list(sig2.parameters)[:4] == ["self", "space_id", "conversation_id", "content"]

# Space CRUD exists (spaces-as-code / promotion pipeline claim, §9)
for name in ("create_space", "update_space", "trash_space"):
    assert hasattr(G, name), f"GenieAPI.{name} MISSING"
sig3 = inspect.signature(G.create_space)
assert "warehouse_id" in sig3.parameters and "serialized_space" in sig3.parameters

# Benchmark/eval API exists (spec §14 cites genie_create_eval_run)
for name in ("genie_create_eval_run", "genie_get_eval_run", "genie_list_eval_results"):
    assert hasattr(G, name), f"GenieAPI.{name} MISSING"

# NEGATIVE claim: there is NO generic "run_sql"/write surface on GenieAPI —
# generated queries are read-only; execution goes through message attachments.
for absent in ("run_sql", "execute_sql", "write_table"):
    assert not hasattr(G, absent), f"unexpected GenieAPI.{absent}"

print("PROBE 01 PASS: GenieAPI surface matches spec claims "
      "(conversation lifecycle, space CRUD, eval runs, no direct-SQL surface)")
