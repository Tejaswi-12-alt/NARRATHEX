"""Streamlit frontend for NARRATHEX."""

from __future__ import annotations

import os
import json
import time
import hashlib
from typing import Any

import streamlit as st
from dotenv import load_dotenv
from urllib.request import urlopen
from urllib.error import URLError

from graph import build_workflow
from models import PREDEFINED_MODELS
from rag import RAGStoreError, add_documents


load_dotenv()


def on_model_change() -> None:
    st.session_state["_model_switching"] = True


def on_documents_change() -> None:
    st.session_state["_documents_uploading"] = True


def ollama_status_message() -> str:
    """Return setup guidance instead of exposing raw Ollama connection errors."""
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
    try:
        with urlopen(f"{host}/api/tags", timeout=2) as response:
            if response.status == 200:
                payload = json.loads(response.read().decode("utf-8"))
                models = [
                    str(item.get("name", "")).strip()
                    for item in payload.get("models", [])
                    if item.get("name")
                ]
                if any(name == "llama3.2:1b" or name.startswith("llama3.2:1b") for name in models):
                    return ""
                if models:
                    names = ", ".join(models)
                    return (
                        "Ollama is running, but the NARRATHEX model is missing.\n\n"
                        f"Installed models: {names}\n\n"
                        "1. Open a terminal\n"
                        "2. Run: `ollama pull llama3.2:1b`\n"
                        "3. Wait for the download to finish\n"
                        "4. Select **Ollama (Local)** again"
                    )
                return (
                    "Ollama is running, but no local models are installed.\n\n"
                    "1. Open a terminal\n"
                    "2. Run: `ollama pull llama3.2:1b`\n"
                    "3. Wait for the download to finish\n"
                    "4. Select **Ollama (Local)** again"
                )
    except (URLError, TimeoutError, OSError):
        pass

    return (
        "Ollama is not running or not installed.\n\n"
        "1. Download Ollama: https://ollama.com/download\n"
        "2. Open a terminal and run: `ollama serve`\n"
        "3. Download the app model: `ollama pull llama3.2:1b`\n"
        "4. Select `OLLAMA_HOST=http://localhost:11434` in `.env`\n"
        "5. Restart this app and select **Ollama (Local)**"
    )


def model_error_message(exc: Exception) -> str:
    """Show plain, live-demo-friendly provider errors."""
    text = str(exc)
    if "503" in text or "UNAVAILABLE" in text or "high demand" in text.lower():
        return (
            "Gemini is busy due to high demand. Wait a moment, "
            "then click Generate story once to try again."
        )
    if "429" in text or "RESOURCE_EXHAUSTED" in text:
        return "The model provider is limiting requests. Wait a moment, then try again."
    return text

st.set_page_config(
    page_title="NARRATHEX",
    page_icon=":sparkles:",
    layout="wide",
)

st.title("NARRATHEX")
st.caption("AI-powered concept explanation through stories")

main_area = st.container()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "topic" not in st.session_state:
    st.session_state.topic = ""
if "response" not in st.session_state:
    st.session_state.response = ""
if "workflow" not in st.session_state:
    st.session_state.workflow = build_workflow()
if "indexed_documents" not in st.session_state:
    st.session_state.indexed_documents = {}


with st.sidebar:
    st.header("Learning setup")
    model_key = st.selectbox(
        "Predefined model",
        options=list(PREDEFINED_MODELS),
        format_func=lambda key: PREDEFINED_MODELS[key].label,
        index=1,
        key="model_key",
        on_change=on_model_change,
    )
    if st.session_state.pop("_model_switching", False):
        with st.spinner(
            f"Loading {PREDEFINED_MODELS[model_key].label}..."
        ):
            time.sleep(0.35)
            if PREDEFINED_MODELS[model_key].provider == "ollama":
                ollama_status_message()
    genre = st.selectbox(
        "Story genre",
        [
            "Sci-Fi",
            "Mystery",
            "Fantasy",
            "Historical",
            "Adventure",
            "Cyberpunk",
            "Detective",
            "Folklore",
            "Space Opera",
            "Thriller",
            "Comedy",
            "Western",
            "Mythological",
            "Dystopian",
            "Children's",
        ],
    )
    difficulty = st.select_slider(
        "Difficulty",
        options=["Beginner", "Intermediate", "Advanced"],
        value="Intermediate",
    )
    rag_enabled = st.toggle("Ground with uploaded RAG notes", value=False)

    if PREDEFINED_MODELS[model_key].provider == "ollama":
        setup_message = ollama_status_message()
        if setup_message:
            with st.expander("Ollama setup", expanded=True):
                st.markdown(setup_message)
        else:
            st.success("Ollama is running")

    st.divider()
    st.subheader("Optional documents")
    uploads = st.file_uploader(
        "Upload TXT, Markdown, or PDF notes",
        type=["txt", "md", "pdf"],
        accept_multiple_files=True,
        on_change=on_documents_change,
    )
    if st.session_state.pop("_documents_uploading", False) and uploads:
        with st.spinner("Uploading and preparing documents..."):
            for file in uploads:
                file.getvalue()

    if rag_enabled and uploads:
        new_files: list[tuple[str, bytes]] = []
        for file in uploads:
            data = file.getvalue()
            fingerprint = hashlib.sha256(data).hexdigest()
            if st.session_state.indexed_documents.get(file.name) != fingerprint:
                new_files.append((file.name, data))

        if new_files:
            try:
                with st.spinner("Reading and indexing uploaded documents..."):
                    count = add_documents(new_files)
                    for filename, data in new_files:
                        fingerprint = hashlib.sha256(data).hexdigest()
                        st.session_state.indexed_documents[filename] = fingerprint
                st.toast(f"Ready: indexed {count} text chunks.", icon=":material/check_circle:")
                st.success("Documents are ready for the story.")
            except RAGStoreError as exc:
                st.error(str(exc))
                st.toast("Document indexing failed.", icon=":material/error:")
            except Exception as exc:
                st.error(f"Document indexing failed: {exc}")
                st.toast("Document indexing failed.", icon=":material/error:")
        else:
            st.success("Uploaded documents are ready")

        for file in uploads:
            st.caption(f"Ready: {file.name}")

    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.topic = ""
        st.session_state.response = ""
        st.rerun()


with main_area:
    topic = st.text_input(
        "Concept or topic",
        key="topic_input",
        value=st.session_state.topic,
        placeholder="For example: Explain photosynthesis as a mystery",
        width="stretch"
    )

    generate_clicked = st.button(
        "Generate story",
        type="primary",
        use_container_width=True,
    )

if generate_clicked:
    value = st.session_state.topic_input.strip()
    if value:
        st.session_state.topic = value
    else:
        st.warning("Please enter a concept or topic.")

if generate_clicked and st.session_state.topic:
    topic = st.session_state.topic.strip()
    if not topic:
        st.warning("Please enter a concept or topic.")
    else:
        st.session_state.topic = topic
        st.session_state.messages = [{"role": "user", "content": topic}]
        st.session_state.response = ""
        try:
            initial_state: dict[str, Any] = {
                "messages": st.session_state.messages,
                "topic": topic,
                "genre": genre,
                "difficulty": difficulty,
                "model_key": model_key,
                "rag_enabled": rag_enabled,
                "mcp_context": "",
                "rag_context": "",
                "response": "",
            }
            with st.status("NARRATHEX is creating your explanation...", expanded=True) as status:
                st.write("1. Looking up genre and concept context")
                st.write("2. Decomposing the concept")
                with st.spinner("Asking the selected model to build the story..."):
                    result = st.session_state.workflow.invoke(initial_state)
                st.write("3. Mapping the story back to concept mechanics")
                status.update(
                    label="Story explanation ready",
                    state="complete",
                    expanded=False,
                )
            st.session_state.messages = result["messages"]
            st.session_state.response = result["response"]
            st.toast("Your NARRATHEX story is ready!", icon=":material/auto_awesome:")
        except Exception as exc:
            if PREDEFINED_MODELS[model_key].provider == "ollama":
                setup_message = ollama_status_message()
                st.error(setup_message or str(exc))
            else:
                st.error(model_error_message(exc))
            st.toast("The request could not be completed.", icon=":material/error:")
            st.session_state.messages.append(
                {"role": "assistant", "content": "I could not complete that request."}
            )


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


prompt = st.chat_input("Ask a follow-up, simplify it, or switch genres")
if prompt:
    prompt = prompt.strip()
    if not prompt:
        st.warning("Please enter a follow-up question.")
    elif not st.session_state.topic:
        st.warning("Generate a concept story first.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        try:
            follow_state: dict[str, Any] = {
                "messages": st.session_state.messages,
                "topic": st.session_state.topic,
                "genre": genre,
                "difficulty": difficulty,
                "model_key": model_key,
                "rag_enabled": rag_enabled,
                "mcp_context": "",
                "rag_context": "",
                "response": st.session_state.response,
            }
            with st.status("Preparing a follow-up answer...", expanded=False) as status:
                with st.spinner("Thinking through your follow-up..."):
                    result = st.session_state.workflow.invoke(follow_state)
                status.update(
                    label="Follow-up answer ready",
                    state="complete",
                    expanded=False,
                )
            st.session_state.messages = result["messages"]
            st.session_state.response = result["response"]
            with st.chat_message("assistant"):
                st.markdown(result["response"])
        except Exception as exc:
            if PREDEFINED_MODELS[model_key].provider == "ollama":
                setup_message = ollama_status_message()
                st.error(setup_message or str(exc))
            else:
                st.error(model_error_message(exc))
            st.toast("The follow-up could not be completed.", icon=":material/error:")
