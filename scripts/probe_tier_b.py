"""Tier (b) live probe (SPEC §17) — READ-ONLY. Makes list/get calls only; prints no secrets.

Run in the same PowerShell window that has DATABRICKS_HOST / DATABRICKS_TOKEN / GENIE_SPACE_ID set:
    C:\\Users\\v-deegarg\\genie-agents\\verify\\.venv\\Scripts\\python.exe C:\\Users\\v-deegarg\\genie-agents\\scripts\\probe_tier_b.py

Claims that have no API surface (Inspect toggle, Subagents beta, pricing window) are reported
as MANUAL and must be checked in the UI with a screenshot.
"""
import json
import os
import sys

from databricks.sdk import WorkspaceClient


def section(title):
    print(f"\n== {title} ==")


def safe(label, fn):
    try:
        return fn()
    except Exception as exc:  # report, don't crash: a missing API is a finding
        print(f"{label}: ERROR {type(exc).__name__}: {str(exc)[:200]}")
        return None


def main() -> int:
    w = WorkspaceClient()
    space_id = os.environ.get("GENIE_SPACE_ID", "")

    section("Workspace identity")
    me = safe("current_user", lambda: w.current_user.me())
    if me:
        print(f"user_name: {me.user_name}")
    print(f"host: {os.environ.get('DATABRICKS_HOST', '')}")

    section("SQL warehouses (trial: max ONE, <=50 DBU/hr)")
    whs = safe("warehouses.list", lambda: list(w.warehouses.list()))
    if whs is not None:
        print(f"warehouse_count: {len(whs)}")
        for wh in whs:
            print(f"- name={wh.name} type={getattr(wh, 'warehouse_type', None)} "
                  f"size={getattr(wh, 'cluster_size', None)} "
                  f"max_clusters={getattr(wh, 'max_num_clusters', None)} "
                  f"state={getattr(wh, 'state', None)}")

    section("Serving endpoints (trial: no GPU; pay-per-token expected)")
    eps = safe("serving_endpoints.list", lambda: list(w.serving_endpoints.list()))
    if eps is not None:
        for e in eps:
            if e.name and e.name.startswith("databricks-"):
                print(f"- {e.name}")

    section("Connections (MCP / external network beat, SPEC §9, §17 tier b)")
    conns = safe("connections.list", lambda: list(w.connections.list()))
    if conns is not None:
        print(f"connection_count: {len(conns)}")
        for c in conns:
            print(f"- name={c.name} type={getattr(c, 'connection_type', None)}")
        if not conns:
            print("No connections found. Jira/Slack MCP beat must degrade (SPEC §9 fallback ladder).")

    section("Genie room (read-only)")
    if space_id:
        sp = safe("genie.get_space", lambda: w.genie.get_space(space_id, include_serialized_space=True))
        if sp is not None and sp.serialized_space:
            cfg = json.loads(sp.serialized_space)
            tables = [t["identifier"] for t in cfg.get("data_sources", {}).get("tables", [])]
            bms = cfg.get("benchmarks", {}).get("questions", [])
            print(f"title: {getattr(sp, 'title', None)}")
            print(f"tables: {tables}")
            print(f"benchmarks: {len(bms)} (spec requires 10)")
            print(f"example_sqls: {len(cfg.get('instructions', {}).get('example_question_sqls', []))} (spec requires 3)")
    else:
        print("GENIE_SPACE_ID not set in this window; skipped.")

    section("MANUAL checks (no API; capture screenshot in the Genie room UI)")
    print("- Inspect (PP): is the Inspect toggle present in the room's Agent mode? (SPEC §17 tier b)")
    print("- Subagents (beta): visible in this workspace? (SPEC §17 tier b)")
    print("- Free-through-Jan-31-2027 pricing line: re-check on the Databricks pricing page (SPEC §15)")
    print("- Read-only SQL claim: run one Genie question and confirm the generated SQL is SELECT-only")

    print("\nPROBE COMPLETE (read-only). Paste this whole output back.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
