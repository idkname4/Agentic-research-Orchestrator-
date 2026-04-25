from __future__ import annotations

from langgraph.graph import END, StateGraph

from argus.agents import (
    document_agent,
    editor_agent,
    finalize_agent,
    planner_agent,
    reporter_agent,
    researcher_agent,
    summarizer_agent,
)
from argus.config import Settings
from argus.state import ArgusState


def build_graph(settings: Settings, vectorstore=None):
    graph = StateGraph(ArgusState)

    graph.add_node("planner", lambda state: planner_agent(state, settings))
    graph.add_node("researcher", lambda state: researcher_agent(state, settings))
    graph.add_node("document", lambda state: document_agent(state, settings, vectorstore=vectorstore))
    graph.add_node("summarizer", lambda state: summarizer_agent(state, settings))
    graph.add_node("reporter", lambda state: reporter_agent(state, settings))
    graph.add_node("editor", lambda state: editor_agent(state, settings))
    graph.add_node("finalize", lambda state: finalize_agent(state, settings))

    graph.set_entry_point("planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "document")
    graph.add_edge("document", "summarizer")
    graph.add_edge("summarizer", "reporter")
    graph.add_edge("reporter", "editor")

    def route_editor(state: ArgusState):
        revision_count = state.get("revision_count", 0)
        if state.get("needs_more_research") and revision_count < settings.max_revision_loops:
            state["revision_count"] = revision_count + 1
            return "researcher"
        return "finalize"

    graph.add_conditional_edges(
        "editor",
        route_editor,
        {
            "researcher": "researcher",
            "finalize": "finalize",
        },
    )
    graph.add_edge("finalize", END)
    return graph.compile()

