"""Export the Genie space to space/sales_space.json (SPEC §7, spaces-as-code).

Reads DATABRICKS_HOST, DATABRICKS_TOKEN and GENIE_SPACE_ID from the environment.
Writes UTF-8 directly (avoids PowerShell's '>' redirect, which writes UTF-16).
Validates the export is parseable JSON before writing. Never hand-edits the content.

    C:\\Users\\v-deegarg\\genie-agents\\verify\\.venv\\Scripts\\python.exe scripts\\export_space.py
"""
import json
import os
import sys

REQUIRED = ("DATABRICKS_HOST", "DATABRICKS_TOKEN", "GENIE_SPACE_ID")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "space", "sales_space.json")


def main() -> int:
    missing = [k for k in REQUIRED if not os.environ.get(k)]
    if missing:
        print("Missing environment variables: " + ", ".join(missing))
        return 2

    from databricks.sdk import WorkspaceClient

    space = WorkspaceClient().genie.get_space(
        os.environ["GENIE_SPACE_ID"], include_serialized_space=True
    )
    raw = space.serialized_space
    if not raw:
        print("Export returned no serialized_space. Check the space ID and permissions.")
        return 1

    try:
        json.loads(raw)
    except json.JSONDecodeError as exc:
        print(f"Export is not valid JSON: {exc}")
        return 1

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(raw if raw.endswith("\n") else raw + "\n")
    print(f"EXPORT OK: wrote {OUT} ({len(raw)} chars)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
