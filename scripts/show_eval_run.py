"""Print the raw eval-run response (field names and values only; no secrets)."""
import json
import os
import sys

from databricks.sdk import WorkspaceClient

RUN_ID = sys.argv[1] if len(sys.argv) > 1 else ""
space_id = os.environ["GENIE_SPACE_ID"]
r = WorkspaceClient().genie.genie_get_eval_run(space_id, RUN_ID)
print(json.dumps(r.as_dict(), indent=2, default=str))
