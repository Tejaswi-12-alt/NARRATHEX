"""LangGraph workflow for NARRATHEX."""

from __future__ import annotations

from typing import Literal, TypedDict

from langgraph.graph import END, StateGraph

from agents import (
    run_concept_decomposer,
    run_follow_up,
    run_narrative_storyteller,
)
from mcp_server import local_mcp_context
from rag import retrieve


class NarrathexState(TypedDict, total=False):
    messages: list[dict[str, str]]
    topic: str
    genre: str
    difficulty: str
    model_key: str
    rag_enabled: bool
    mcp_context: str
    rag_context: str
    response: str
    concept_map: str


def route_turn(state: NarrathexState) -> Literal["generate", "follow_up"]:
    """Route a first concept request or a later follow-up."""
    if state.get("response") and state.get("messages"):
        last = state["messages"][-1]
        if last.get("role") == "user":
            return "follow_up"
    return "generate"


def mcp_lookup(state: NarrathexState) -> NarrathexState:
    """Get practical genre and glossary context from the local MCP module."""
    state["mcp_context"] = local_mcp_context(
        state.get("topic", ""),
        state.get("genre", "Sci-Fi"),
    )
    return state


def rag_lookup(state: NarrathexState) -> NarrathexState:
    """Optionally retrieve relevant context from uploaded Chroma documents."""
    if not state.get("rag_enabled", False):
        state["rag_context"] = ""
        return state

    messages = state.get("messages", [])
    query = state.get("topic", "")
    if messages:
        query = f"{query} {messages[-1].get('content', '')}"
    state["rag_context"] = retrieve(query)
    return state


def generate_story(state: NarrathexState) -> NarrathexState:
    concept_map = run_concept_decomposer(
        state["model_key"],
        state["topic"],
        state["difficulty"],
        state.get("rag_context", ""),
        state.get("mcp_context", ""),
    )
    response = run_narrative_storyteller(
        state["model_key"],
        state["topic"],
        state["genre"],
        state["difficulty"],
        concept_map,
        state.get("rag_context", ""),
        state.get("mcp_context", ""),
    )
    state["concept_map"] = concept_map
    state["response"] = response
    state["messages"].append({"role": "assistant", "content": response})
    return state


def follow_up_chat(state: NarrathexState) -> NarrathexState:
    messages = state.get("messages", [])
    user_message = messages[-1].get("content", "") if messages else ""
    response = run_follow_up(
        state["model_key"],
        state["topic"],
        state["genre"],
        state["difficulty"],
        state.get("response", ""),
        user_message,
        state.get("rag_context", ""),
        state.get("mcp_context", ""),
    )
    state["response"] = response
    state["messages"].append({"role": "assistant", "content": response})
    return state


def build_workflow():
    """Build and compile the StateGraph used by the Streamlit UI."""
    builder = StateGraph(NarrathexState)
    builder.add_node("route", lambda state: state)
    builder.add_node("mcp", mcp_lookup)
    builder.add_node("rag", rag_lookup)
    builder.add_node("generate", generate_story)
    builder.add_node("follow_up", follow_up_chat)

    builder.set_entry_point("route")
    builder.add_conditional_edges(
        "route",
        route_turn,
        {"generate": "mcp", "follow_up": "mcp"},
    )
    builder.add_edge("mcp", "rag")
    builder.add_conditional_edges(
        "rag",
        lambda state: "generate" if not state.get("response") else "follow_up",
        {"generate": "generate", "follow_up": "follow_up"},
    )
    builder.add_edge("generate", END)
    builder.add_edge("follow_up", END)
    return builder.compile()

