"""Agno agents used by NARRATHEX LangGraph nodes."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

try:
    from agno.agent import Agent
except ImportError:
    Agent = None  # type: ignore[assignment]

from models import PREDEFINED_MODELS, get_predefined_model


class AgentRunError(RuntimeError):
    """Raised when an Agno agent cannot execute."""


def _provider_profile(model_key: str) -> tuple[list[str], str]:
    """Return extra instructions and a prompt addendum for each provider."""
    config = PREDEFINED_MODELS.get(model_key)
    provider = config.provider if config else "unknown"

    if provider == "gemini":
        return (
            [
                "Prefer complete academic accuracy and precise cause-and-effect explanations.",
                "Use 3-5 meaningful examples when they improve understanding.",
            ],
            "GEMINI PROFILE: Give a complete, polished, well-structured answer.",
        )

    if provider == "groq":
        return (
            [
                "Use a strict output structure with short numbered sections.",
                "Keep each section concise and include all required core mechanics.",
                "If information is uncertain, say that it is uncertain instead of guessing.",
            ],
            "GROQ PROFILE: Optimize for fast, clear, structured output with no repetition.",
        )

    if provider == "ollama":
        return (
            [
                "Use only the supplied topic and context.",
                "Do not add names, dates, equations, quotes, or facts you cannot verify.",
                "Keep the story short and factual.",
                "Repeat no more than three core mechanics.",
                "If details are uncertain, keep the explanation general.",
                "Use simple headings and short paragraphs.",
            ],
            "OLLAMA PROFILE: Prioritize factual safety and a simple local-model output.",
        )

    return (
        ["Keep the answer accurate and concise."],
        "STANDARD PROFILE: Produce a clear academic explanation.",
    )


def _agent(model_key: str, instructions: list[str], name: str) -> Any:
    if Agent is None:
        raise AgentRunError(
            "Agno is not installed. Run pip install -r requirements.txt."
        )
    model = get_predefined_model(model_key)
    return Agent(name=name, model=model, instructions=instructions)


@lru_cache(maxsize=64)
def run_concept_decomposer(
    model_key: str, topic: str, difficulty: str, rag_context: str, mcp_context: str
) -> str:
    """Break a topic into mechanisms and student-friendly learning parts."""
    extra_instructions, profile = _provider_profile(model_key)
    agent = _agent(
        model_key,
        [
            "You are a precise academic concept decomposer.",
            "Return at most 5 concise core ideas.",
            "Use only simple English.",
            "Use short sentences and familiar words in every response.",
            "Explain difficult terms in one simple phrase immediately after using them.",
            "Do not use dense academic language, jargon, or complex sentence structures.",
            "Write for a 6th-class student while keeping the explanation accurate for a professor.",
            "Make terms accessible for the requested difficulty.",
            "First explain each idea plainly, then preserve the important academic detail.",
            "Keep the response short and keep the core concept mechanically accurate.",
            "Use grounded context when supplied; do not invent citations.",
        ] + extra_instructions,
        "Concept Decomposer",
    )
    prompt = (
        f"Topic: {topic}\nDifficulty: {difficulty}\n"
        f"{profile}\n"
        "Audience: Write for a 6th-class student. "
        "Use simple English and retain complete conceptual accuracy for a professor.\n"
        f"MCP context:\n{mcp_context or 'Not available'}\n"
        f"Uploaded note context:\n{rag_context or 'No uploaded notes supplied'}\n\n"
        "Produce briefly: (1) Core ideas, (2) Simple definitions, "
        "(3) Cause-and-effect mechanics, (4) A two-sentence summary."
    )
    return _run(agent, prompt)


@lru_cache(maxsize=64)
def run_narrative_storyteller(
    model_key: str,
    topic: str,
    genre: str,
    difficulty: str,
    concept_map: str,
    rag_context: str,
    mcp_context: str,
) -> str:
    """Create a story and explicitly map each narrative beat to a concept mechanic."""
    extra_instructions, profile = _provider_profile(model_key)
    agent = _agent(
        model_key,
        [
            "You are an engaging academic narrative storyteller.",
            "Stay scientifically or conceptually accurate.",
            "Map story characters, objects, conflicts, and resolutions back to the concept.",
            "Use the requested genre and difficulty naturally.",
            "Write the complete story in simple English.",
            "Use short sentences, familiar words, simple dialogue, and clear paragraph transitions.",
            "Avoid rare words, complex grammar, long clauses, and unnecessary jargon.",
            "Explain any required technical term in plain words through a character action or example.",
            "Keep enough depth and precision for a professor while remaining easy for a 6th-class student.",
            "Never distort or omit the core concept merely to make it simple.",
            "Target about 350-500 words and avoid unnecessary background.",
        ] + extra_instructions,
        "Narrative Storyteller",
    )
    prompt = (
        f"Topic: {topic}\nGenre: {genre}\nDifficulty: {difficulty}\n"
        f"{profile}\n"
        "Audience: A 6th-class student. "
        "The story must use simple English while preserving all essential mechanics for a professor.\n"
        f"Concept decomposition:\n{concept_map}\n"
        f"Genre/reference context:\n{mcp_context or 'Not available'}\n"
        f"Uploaded note context:\n{rag_context or 'No uploaded notes supplied'}\n\n"
        "Write a concise engaging story, then provide:\n"
        "1) Two to four core mechanics explained in simple language\n"
        "2) A short numbered story-to-mechanism mapping\n"
        "3) One check-for-understanding question"
    )
    return _run(agent, prompt)


@lru_cache(maxsize=128)
def run_follow_up(
    model_key: str,
    topic: str,
    genre: str,
    difficulty: str,
    prior_response: str,
    user_message: str,
    rag_context: str,
    mcp_context: str,
) -> str:
    """Answer a conversational follow-up while retaining concept and genre context."""
    extra_instructions, profile = _provider_profile(model_key)
    agent = _agent(
        model_key,
        [
            "You are NARRATHEX's conversational explainer.",
            "Answer follow-ups clearly, preserving the topic, genre, and difficulty.",
            "Use only simple English: short sentences, common words, and direct explanations.",
            "Explain difficult terms with a short everyday example.",
            "Keep answers understandable to a 6th-class student and academically valid for a professor.",
            "If asked to switch genre or simplify, do so explicitly.",
        ] + extra_instructions,
        "Conversational Explainer",
    )
    prompt = (
        f"Topic: {topic}\nGenre: {genre}\nDifficulty: {difficulty}\n"
        f"{profile}\n"
        f"Previous explanation:\n{prior_response}\n"
        f"MCP context:\n{mcp_context or 'Not available'}\n"
        f"Uploaded note context:\n{rag_context or 'No uploaded notes supplied'}\n\n"
        f"User follow-up: {user_message}"
    )
    return _run(agent, prompt)


def _run(agent: Any, prompt: str) -> str:
    try:
        result = agent.run(prompt)
        content = getattr(result, "content", result)
        text = str(content).strip()
        if not text:
            raise AgentRunError("The model returned an empty response.")
        return text
    except AgentRunError:
        raise
    except Exception as exc:
        text_error = str(exc)
        if "503" in text_error or "UNAVAILABLE" in text_error or "high demand" in text_error.lower():
            raise AgentRunError(
                "Gemini is busy due to high demand (503). "
                "Wait a moment, then click Generate story once."
            ) from exc
        if "429" in text_error or "RESOURCE_EXHAUSTED" in text_error:
            raise AgentRunError(
                "The model provider is limiting requests (429). "
                "Wait a moment, then try once more."
            ) from exc
        raise AgentRunError(
            f"The selected model could not complete the request: {exc}"
        ) from exc
