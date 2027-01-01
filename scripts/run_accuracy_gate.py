"""Step 7 — Genie accuracy gate (SPEC §14). Pre-registered bar: >= 9 of 10 benchmarks pass.

Starts ONE eval run over the room's benchmarks, polls until it finishes, and prints per-question
results. Reads DATABRICKS_HOST / DATABRICKS_TOKEN / GENIE_SPACE_ID from the environment.

    C:\\Users\\v-deegarg\\genie-agents\\verify\\.venv\\Scripts\\python.exe C:\\Users\\v-deegarg\\genie-agents\\scripts\\run_accuracy_gate.py
"""
import json
import os
import sys
import time

from databricks.sdk import WorkspaceClient

BAR = 9
POLL_SECONDS = 10
MAX_WAIT_SECONDS = 900


def main() -> int:
    space_id = os.environ.get("GENIE_SPACE_ID")
    if not space_id:
        print("GENIE_SPACE_ID is not set in this window.")
        return 2

    w = WorkspaceClient()
    run = w.genie.genie_create_eval_run(space_id)
    run_id = run.eval_run_id if hasattr(run, "eval_run_id") else run.id
    print(f"EVAL RUN STARTED: {run_id}")

    deadline = time.monotonic() + MAX_WAIT_SECONDS
    state = None
    while time.monotonic() < deadline:
        status = w.genie.genie_get_eval_run(space_id, run_id)
        # SDK returns an enum whose str() is "EVALUATIONSTATUSTYPE.DONE"; keep only the last part.
        raw = getattr(status, "eval_run_status", None)
        state = str(getattr(raw, "value", raw) or "").upper().split(".")[-1]
        print(f"status: {state} (done {status.num_done}/{status.num_questions})")
        if state in ("DONE", "FAILED", "CANCELLED"):
            break
        time.sleep(POLL_SECONDS)
    else:
        print("TIMEOUT waiting for eval run. Re-run later with the same run ID.")
        return 1

    passed = int(status.num_correct or 0)
    total = int(status.num_questions or 0)
    print(f"needs_review: {status.num_needs_review}")
    print(f"\nSCORE: {passed}/{total} (bar {BAR}/10)")
    verdict = "GATE PASS" if total >= 10 and passed >= BAR else "GATE FAIL"
    print(verdict)
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "space", "accuracy_gate_result.json"), "w", encoding="utf-8") as fh:
        json.dump({"run_id": run_id, "passed": passed, "total": total, "bar": BAR,
                   "verdict": verdict}, fh, indent=2)
    return 0 if verdict == "GATE PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
