from __future__ import annotations

import argparse

from argus.config import load_settings
from argus.graph import build_graph
from argus.retrieval import build_temp_kb


def main():
    parser = argparse.ArgumentParser(description="Run Argus research pipeline.")
    parser.add_argument("query", help="Research query")
    parser.add_argument(
        "--files",
        nargs="*",
        default=[],
        help="Optional PDF/TXT/MD files for grounding",
    )
    args = parser.parse_args()

    settings = load_settings()
    vectorstore = build_temp_kb(args.files, settings) if args.files else None
    app = build_graph(settings, vectorstore=vectorstore)
    final_state = app.invoke(
        {
            "user_query": args.query,
            "revision_count": 0,
            "uploaded_paths": args.files,
        }
    )
    print(final_state.get("final_report", "No report generated."))


if __name__ == "__main__":
    main()

