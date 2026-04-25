from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict


class ArgusState(TypedDict, total=False):
    user_query: str
    planner_queries: List[str]
    web_findings: List[Dict[str, Any]]
    document_findings: List[str]
    summarized_findings: List[str]
    draft_report: str
    final_report: str
    critique: Optional[str]
    needs_more_research: bool
    revision_count: int
    uploaded_paths: List[str]
