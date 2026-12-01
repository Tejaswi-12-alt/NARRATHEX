"""Local FastMCP server for NARRATHEX context tools and resources."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP


mcp = FastMCP(
    "NARRATHEX",
    host=os.getenv("MCP_HOST", "127.0.0.1"),
    port=int(os.getenv("MCP_PORT", "8000")),
)
NOTES_DIR = Path(__file__).resolve().parent / "concept_notes"
NOTES_DIR.mkdir(exist_ok=True)


GENRE_GUIDELINES: dict[str, str] = {
    "Sci-Fi": "Use technology, systems, trade-offs, a futuristic problem, and clear cause-and-effect.",
    "Mystery": "Use clues, uncertainty, deductions, red herrings, and a resolution that reveals the logic.",
    "Fantasy": "Use magical rules, quests, symbolic conflict, and explicitly stated limitations.",
    "Historical": "Use a plausible era, named-period constraints, human stakes, and modern analogy carefully.",
    "Adventure": "Use a clear journey, meaningful obstacles, teamwork, and steady cause-and-effect.",
    "Cyberpunk": "Use futuristic technology, digital systems, ethical choices, and concrete system mechanics.",
    "Detective": "Use observations, evidence, deductions, suspects, and a logically explained conclusion.",
    "Folklore": "Use a timeless cultural-style tale, symbols, a lesson, and clear rules without stereotypes.",
    "Space Opera": "Use a vast setting, exploration, diplomacy or conflict, and visible scientific trade-offs.",
    "Thriller": "Use urgency and stakes while keeping the explanation accurate and avoiding unnecessary danger.",
    "Comedy": "Use friendly humor, misunderstandings, and relatable characters while preserving accuracy.",
    "Western": "Use frontier constraints, community needs, resource trade-offs, and clear problem-solving.",
    "Mythological": "Use heroic quests and symbolic trials with mechanics translated into understandable terms.",
    "Dystopian": "Use controlled systems, consequences, social trade-offs, and clear causal mechanisms.",
    "Children's": "Use warmth, simple words, short scenes, repetition, and a memorable everyday analogy.",
}

CONCEPT_GLOSSARY: dict[str, str] = {
    "photosynthesis": "Plants convert light energy into chemical energy through chlorophyll.",
    "neural network": "Layered mathematical functions learn patterns by adjusting weights from example data.",
    "gravity": "Masses attract one another; in general relativity, gravity reflects spacetime curvature.",
    "entropy": "A measure of energy dispersal or uncertainty used in thermodynamics and information theory.",
    "blockchain": "A distributed ledger stores linked records using consensus and cryptographic validation.",
    "recursion": "A procedure calls a simpler instance of itself until reaching a stopping base case.",
}


@mcp.tool()
def genre_guidelines(genre: str) -> str:
    """Return writing and analogy guidelines for one supported genre."""
    return GENRE_GUIDELINES.get(
        genre,
        "Use a vivid setting, clear characters, concrete conflict, and direct concept mapping.",
    )


@mcp.tool()
def concept_glossary_lookup(topic: str) -> str:
    """Look up a short, practical definition for a known concept topic."""
    normalized = topic.strip().lower()
    for name, definition in CONCEPT_GLOSSARY.items():
        if name in normalized or normalized in name:
            return f"{name.title()}: {definition}"
    return (
        f"No glossary entry is available for '{topic}'. "
        "Use the model to explain the concept and cite its core mechanics."
    )


@mcp.tool()
def save_concept_notes(topic: str, concept_map: str, story: str) -> str:
    """Save generated concept and narrative notes as a local JSON file."""
    slug = "".join(ch.lower() if ch.isalnum() else "-" for ch in topic).strip("-")
    slug = slug[:60] or "untitled"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = NOTES_DIR / f"{slug}-{stamp}.json"
    payload: dict[str, Any] = {
        "topic": topic,
        "concept_map": concept_map,
        "story": story,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


@mcp.resource("mythos://genres")
def genre_resource() -> str:
    """List available genre guidance names."""
    return json.dumps(GENRE_GUIDELINES)


def local_mcp_context(topic: str, genre: str) -> str:
    """Best-effort context lookup that also works while FastMCP is not running."""
    try:
        return (
            f"Genre guidance: {genre_guidelines.fn(genre)}\n"
            f"Reference lookup: {concept_glossary_lookup.fn(topic)}"
        )
    except AttributeError:
        # Keeps demos running even when MCP decorator internals differ by package version.
        return (
            f"Genre guidance: {GENRE_GUIDELINES.get(genre, 'Use clear cause-and-effect.')}\n"
            f"Reference lookup: {CONCEPT_GLOSSARY.get(topic.lower(), 'No local glossary entry.')}"
        )


if __name__ == "__main__":
    mcp.run(transport="streamable-http")

