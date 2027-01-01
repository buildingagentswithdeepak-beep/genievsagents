"""Read-only: per-question details for an eval run (Genie's SQL vs benchmark answer). No new compute."""
import json
import os
import sys

from databricks.sdk import WorkspaceClient

RUN_ID = sys.argv[1]
space_id = os.environ["GENIE_SPACE_ID"]
w = WorkspaceClient()
results = w.genie.genie_list_eval_results(space_id, RUN_ID).eval_results or []
for r in results:
    detail = w.genie.genie_get_eval_result_details(space_id, RUN_ID, r.result_id)
    print("=" * 70)
    print("QUESTION:", r.question)
    print("BENCHMARK SQL:", r.benchmark_answer)
    print("DETAILS:")
    print(json.dumps(detail.as_dict(), indent=2, default=str))
