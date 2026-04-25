from __future__ import annotations

import json
from typing import Any, Dict, List

from tavily import TavilyClient

from argus.config import Settings
from argus.llm import build_llm
from argus.state import ArgusState


def _safe_json_list(text: str) -> List[str]:
    try:
        data = json.loads(text)
        if isinstance(data, list):
            return [str(x).strip() for x in data if str(x).strip()]
    except json.JSONDecodeError:
        pass
    lines = [line.strip("- ").strip() for line in text.splitlines() if line.strip()]
    return [line for line in lines if line]


def planner_agent(state: ArgusState, settings: Settings) -> Dict[str, Any]:
    llm = build_llm(settings)
    prompt = f"""
You are the Planner Agent for a research system.
User query: {state["user_query"]}

Generate exactly 3 targeted web research queries that together answer the user query.
Return ONLY a JSON array of strings.
"""
    resp = llm.invoke(prompt)
    planner_queries = _safe_json_list(resp.content)[:3]
    return {"planner_queries": planner_queries}


def researcher_agent(state: ArgusState, settings: Settings) -> Dict[str, Any]:
    client = TavilyClient()
    findings: List[Dict[str, Any]] = []
    for q in state.get("planner_queries", []):
        result = client.search(query=q, max_results=settings.top_k_web_results)
        for item in result.get("results", []):
            findings.append(
                {
                    "query": q,
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "content": item.get("content", ""),
                    "score": item.get("score"),
                }
            )
    return {"web_findings": findings}


def document_agent(state: ArgusState, settings: Settings, vectorstore=None) -> Dict[str, Any]:
    if vectorstore is None:
        return {"document_findings": []}
    retriever = vectorstore.as_retriever(search_kwargs={"k": 8})
    docs = retriever.invoke(state["user_query"])
    findings = [d.page_content for d in docs]
    return {"document_findings": findings}


def summarizer_agent(state: ArgusState, settings: Settings) -> Dict[str, Any]:
    llm = build_llm(settings)
    web_context = "\n".join(
        [
            f"- [{f.get('title')}]({f.get('url')}): {f.get('content')}"
            for f in state.get("web_findings", [])[:20]
        ]
    )
    doc_context = "\n".join([f"- {x}" for x in state.get("document_findings", [])[:20]])
    prompt = f"""
You are a research summarizer.
Task: distill key facts into concise, evidence-grounded bullets.

User query:
{state["user_query"]}

Web findings:
{web_context if web_context else "None"}

Document findings:
{doc_context if doc_context else "None"}

Output:
- 8 to 12 bullet points
- each bullet should be specific and non-redundant
- mention uncertainty if evidence is weak
"""
    resp = llm.invoke(prompt)
    bullets = [line.strip() for line in resp.content.splitlines() if line.strip()]
    return {"summarized_findings": bullets}


def reporter_agent(state: ArgusState, settings: Settings) -> Dict[str, Any]:
    llm = build_llm(settings)
    bullets = "\n".join(state.get("summarized_findings", []))
    source_list = "\n".join(
        [f"- {f.get('title', 'Untitled')} - {f.get('url', '')}" for f in state.get("web_findings", [])[:15]]
    )
    prompt = f"""
Write an academic-style markdown report.
Title should align with the query.

User query:
{state["user_query"]}

Findings:
{bullets}

Sources:
{source_list if source_list else "No web sources."}

Required sections:
1) Executive Overview
2) Key Findings
3) Market / Policy / Technical Analysis (as relevant)
4) Risks, Gaps, and Contradictions
5) Conclusion
6) Sources
"""
    resp = llm.invoke(prompt)
    return {"draft_report": resp.content}


def editor_agent(state: ArgusState, settings: Settings) -> Dict[str, Any]:
    llm = build_llm(settings)
    prompt = f"""
You are an editorial critic.
Evaluate if the draft report has enough support and specificity.
If weak, request one precise follow-up search topic.

User query: {state["user_query"]}

Draft:
{state.get("draft_report", "")}

Return exactly JSON:
{{
  "needs_more_research": true/false,
  "critique": "short reason",
  "follow_up_query": "optional follow-up topic"
}}
"""
    raw = llm.invoke(prompt).content
    needs_more_research = False
    critique = ""
    follow_up_query = ""
    try:
        parsed = json.loads(raw)
        needs_more_research = bool(parsed.get("needs_more_research", False))
        critique = str(parsed.get("critique", ""))
        follow_up_query = str(parsed.get("follow_up_query", "")).strip()
    except json.JSONDecodeError:
        critique = "Editor output was not valid JSON. Proceeding with current draft."

    updates: Dict[str, Any] = {"critique": critique, "needs_more_research": needs_more_research}
    if needs_more_research and follow_up_query:
        planner_queries = state.get("planner_queries", [])
        planner_queries.append(follow_up_query)
        updates["planner_queries"] = planner_queries
    return updates


def finalize_agent(state: ArgusState, settings: Settings) -> Dict[str, Any]:
    final = state.get("draft_report", "")
    if state.get("critique"):
        final += f"\n\n---\n\n_Editor Note: {state['critique']}_\n"
    return {"final_report": final}

