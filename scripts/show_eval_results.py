"""Read-only: list per-question results for an eval run (no new compute)."""
import json
import os
import sys

from databricks.sdk import WorkspaceClient

RUN_ID = sys.argv[1]
space_id = os.environ["GENIE_SPACE_ID"]
w = WorkspaceClient()
resp = w.genie.genie_list_eval_results(space_id, RUN_ID)
print(json.dumps(resp.as_dict(), indent=2, default=str))
