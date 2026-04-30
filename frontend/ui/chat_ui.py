import streamlit as st
from ui.shared import post_json, post_files, get_json, API_BASE
import requests
from datetime import datetime
import os
from typing import Optional, List


# ------------------------------------------------------------------
# Greeting helper
# ------------------------------------------------------------------

def get_greeting():
    hour = datetime.now().hour
    if hour < 12:
        return "Good morning, how can I help?"
    elif hour < 17:
        return "Good afternoon, how can I help?"
    else:
        return "Good evening, how can I help?"


# ------------------------------------------------------------------
# Model fetching (cached in session_state after first call)
# ------------------------------------------------------------------

def _fetch_models() -> List[dict]:
    """
    Fetch available LLM providers from GET /models.
    Result is cached in session_state for the browser session so we
    don't hammer the backend on every rerun.

    Returns list of model dicts: [{id, display_name, available, description}]
    Falls back to empty list on any error — caller degrades gracefully.
    """
    if "available_models" in st.session_state:
        return st.session_state["available_models"]
    try:
        resp = get_json("/models")
        if resp and resp.ok:
            models = resp.json().get("models", [])
            st.session_state["available_models"] = models
            return models
    except Exception:
        pass
    return []


def _model_label(model: dict) -> str:
    """Format a model dict into a display label for the selectbox."""
    icon = "✓" if model.get("available") else "✗"
    return f"{icon}  {model['display_name']}"


# ------------------------------------------------------------------
# Source / citation helpers (unchanged from original)
# ------------------------------------------------------------------

def _group_sources(sources: list) -> dict:
    doc_groups = {}
    for src in sources:
        metadata    = src.get("metadata", {})
        source_type = metadata.get("source_type", "document")
        if source_type != "document":
            continue
        source_path = metadata.get("source", "")
        filename    = (
            os.path.basename(source_path) if source_path else "Unknown source"
        )
        page = metadata.get("page")
        if filename not in doc_groups:
            doc_groups[filename] = set() if page is not None else None
        if page is not None and doc_groups[filename] is not None:
            doc_groups[filename].add(int(page) + 1)
    return {
        filename: sorted(pages) if pages is not None else None
        for filename, pages in doc_groups.items()
    }


def _render_sources(sources: list) -> None:
    if not sources:
        return
    doc_groups = _group_sources(sources)
    if not doc_groups:
        return
    source_lines = []
    for filename, pages in doc_groups.items():
        if pages is None:
            source_lines.append(f"📄 {filename}")
        elif len(pages) == 1:
            source_lines.append(f"📄 {filename}  •  Page {pages[0]}")
        else:
            pages_str = ", ".join(str(p) for p in pages)
            source_lines.append(f"📄 {filename}  •  Pages {pages_str}")
    if source_lines:
        sources_md = "  \n".join(source_lines)
        st.markdown(
            f"<div style='font-size:0.8rem; color:#6B8FA3; "
            f"margin-top:4px;'>{sources_md}</div>",
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------------
# Upload notification helper (unchanged from original)
# ------------------------------------------------------------------

def _show_upload_notification(result: dict) -> None:
    indexed     = result.get("indexed", [])
    duplicates  = result.get("skipped_duplicates", [])
    unsupported = result.get("skipped_unsupported", [])
    failed      = result.get("failed", [])
    source      = result.get("source", "direct")
    label = "ZIP" if source == "zip" else "upload"

    if indexed:
        st.toast(f"{len(indexed)} file(s) indexed from {label}.")
    elif not duplicates and not unsupported and not failed:
        st.toast("No files were processed.")

    if duplicates:
        with st.expander(f"{len(duplicates)} already indexed (skipped)"):
            for name in duplicates:
                st.caption(f"- {name}")
    if unsupported:
        with st.expander(f"{len(unsupported)} unsupported file type(s) skipped"):
            for name in unsupported:
                st.caption(f"- {name}")
    if failed:
        with st.expander(f"{len(failed)} file(s) failed to load"):
            for item in failed:
                if isinstance(item, dict):
                    st.caption(
                        f"- **{item.get('file', '?')}** — {item.get('reason', '')}"
                    )
                else:
                    st.caption(f"- {item}")


# ------------------------------------------------------------------
# Document list fetcher (session-aware)
# ------------------------------------------------------------------

def _fetch_known_files(session_id: Optional[str], persistent: bool) -> set:
    """
    Return the set of filenames currently indexed for this context.

    - persistent=True  → GET /documents (global store, no session_id)
    - persistent=False → GET /documents?session_id=<id> (session store)

    Falls back to empty set on error.
    """
    try:
        params = {}
        if not persistent and session_id:
            params["session_id"] = session_id
        resp = get_json("/documents", params=params if params else None)
        if resp and resp.status_code == 200:
            return set(resp.json().get("documents", []))
    except Exception:
        pass
    return set()


# ------------------------------------------------------------------
# Main render function
# ------------------------------------------------------------------

def render_chat_ui():

    # ------------------------------------------------------------------
    # Session state initialisation
    # ------------------------------------------------------------------
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Session ID tracking — backend returns one on first /chat call
    if "session_id" not in st.session_state:
        st.session_state.session_id = None

    # Model selection — None means use server default (LLM_PROVIDER env var)
    if "selected_model" not in st.session_state:
        st.session_state.selected_model = None

    # Persistent storage — False = session-scoped docs (default)
    if "persistent_storage" not in st.session_state:
        st.session_state.persistent_storage = False

    if "known_files" not in st.session_state:
        # Load initial file list based on current storage mode
        st.session_state.known_files = _fetch_known_files(
            st.session_state.session_id,
            st.session_state.persistent_storage,
        )

    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0

    if "pending_query" not in st.session_state:
        st.session_state.pending_query = None

    if "last_upload_results" not in st.session_state:
        st.session_state.last_upload_results = []

    # ------------------------------------------------------------------
    # Greeting placeholder (cleared once chat starts)
    # ------------------------------------------------------------------
    greeting_placeholder = st.empty()

    # ------------------------------------------------------------------
    # Query handler
    # ------------------------------------------------------------------
    def _handle_query(query, placeholder):
        with st.spinner("Generating answer..."):
            history_payload = []
            for msg in st.session_state.chat_history:
                if isinstance(msg, tuple):
                    h_role, h_content = msg[0], msg[1]
                else:
                    h_role, h_content = msg["role"], msg["content"]
                history_payload.append({"role": h_role, "content": h_content})

            try:
                resp = post_json("/chat", {
                    "query":              query,
                    "history":            history_payload,
                    "session_id":         st.session_state.session_id,
                    "model":              st.session_state.selected_model,
                    "persistent_storage": st.session_state.persistent_storage,
                })

                if resp.ok:
                    data       = resp.json()
                    answer     = data.get("answer", "")
                    sources    = data.get("sources", [])
                    session_id = data.get("session_id")

                    # Capture session_id from backend (auto-created on first message)
                    if session_id and not st.session_state.session_id:
                        st.session_state.session_id = session_id

                    st.chat_message("assistant").write(answer)
                    st.session_state.chat_history.append({
                        "role":    "assistant",
                        "content": answer,
                        "sources": sources,
                    })
                    _render_sources(sources)

                elif resp.status_code == 404:
                    st.error("No documents found. Please upload documents first.")
                elif resp.status_code == 401:
                    # Token expired — clear and let get_token() refresh on next call
                    st.session_state.pop("auth_token", None)
                    st.error("Session expired. Please refresh the page.")
                elif resp.status_code == 500:
                    st.error("Server error while generating answer.")
                else:
                    st.write("**Status Code:**", resp.status_code)
                    st.code(resp.text[:2000], language="html")

            except Exception as e:
                st.error("Cannot connect to backend. Is the server running?")
                st.code(str(e))
            finally:
                placeholder.empty()

    # ------------------------------------------------------------------
    # Drain pending query (fires after state-mutating reruns)
    # ------------------------------------------------------------------
    if st.session_state.pending_query:
        user_query = st.session_state.pending_query
        st.session_state.pending_query = None
        st.chat_message("user").write(user_query)
        st.session_state.chat_history.append({
            "role":    "user",
            "content": user_query,
            "sources": None,
        })
        _handle_query(user_query, greeting_placeholder)

    # ------------------------------------------------------------------
    # Greeting (shown only when chat history is empty)
    # ------------------------------------------------------------------
    if not st.session_state.chat_history:
        from ui.theme import get_greeting_color
        no_docs_hint = (
            '<p style="font-size:0.88rem; color:#9AACBB; margin:0; text-align:center;">'
            'Upload documents from the sidebar to get started.'
            '</p>'
            if not st.session_state.known_files else ""
        )
        greeting_color = get_greeting_color()
        greeting_html = f"""
        <div style="
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            height: calc(100vh - 220px);
            gap: 10px;
        ">
            <p style="
                font-size: 1.85rem;
                font-weight: 600;
                color: {greeting_color};
                margin: 0;
                letter-spacing: -0.4px;
                text-align: center;
            ">{get_greeting()}</p>
            {no_docs_hint}
        </div>
        """
        greeting_placeholder.markdown(greeting_html, unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # Render chat history
    # ------------------------------------------------------------------
    for msg in st.session_state.chat_history:
        if isinstance(msg, tuple):
            role, content, sources = msg[0], msg[1], None
        else:
            role    = msg["role"]
            content = msg["content"]
            sources = msg.get("sources")
        st.chat_message(role).write(content)
        if sources:
            _render_sources(sources)

    # ------------------------------------------------------------------
    # Sidebar
    # ------------------------------------------------------------------
    with st.sidebar:

        # ── Drain upload notifications ────────────────────────────────
        if st.session_state.last_upload_results:
            for _result in st.session_state.last_upload_results:
                _show_upload_notification(_result)
            st.session_state.last_upload_results = []

        # ── Model selector ────────────────────────────────────────────
        st.markdown("#### Model")
        models = _fetch_models()

        if models:
            labels = [_model_label(m) for m in models]
            ids    = [m["id"] for m in models]

            # Determine current index from selected_model
            try:
                current_idx = ids.index(st.session_state.selected_model) if st.session_state.selected_model else 0
            except ValueError:
                current_idx = 0

            chosen_idx = st.selectbox(
                "LLM Provider",
                options=range(len(labels)),
                format_func=lambda i: labels[i],
                index=current_idx,
                label_visibility="collapsed",
            )
            st.session_state.selected_model = ids[chosen_idx]

            # Show description of selected model
            chosen_model = models[chosen_idx]
            desc = chosen_model.get("description", "")
            if desc:
                st.caption(desc)
            if not chosen_model.get("available"):
                st.warning(
                    "This provider is not configured (missing API key or URL). "
                    "Chat will fail until the corresponding env var is set.",
                    icon="⚠️",
                )
        else:
            st.caption("Could not load model list. Using server default.")

        st.divider()

        # ── Storage mode toggle ───────────────────────────────────────
        st.markdown("#### Storage Mode")

        prev_persistent = st.session_state.persistent_storage
        new_persistent  = st.toggle(
            "Persistent storage",
            value=prev_persistent,
            help=(
                "ON  — documents are shared globally across all conversations.\n"
                "OFF — documents are scoped to this session only (default)."
            ),
        )

        if new_persistent != prev_persistent:
            # Storage mode changed — start a fresh session so the new
            # mode takes effect cleanly.
            st.session_state.persistent_storage = new_persistent
            st.session_state.session_id         = None
            st.session_state.chat_history       = []
            st.session_state.known_files        = _fetch_known_files(None, new_persistent)
            st.session_state.uploader_key      += 1
            st.rerun()

        if new_persistent:
            st.caption("📦 Docs shared globally.")
        else:
            st.caption("🔒 Docs scoped to this session.")

        st.divider()

        # ── New Conversation button ───────────────────────────────────
        if st.button("🗒️  New Conversation", use_container_width=True):
            st.session_state.chat_history  = []
            st.session_state.session_id    = None
            st.session_state.known_files   = _fetch_known_files(
                None, st.session_state.persistent_storage
            )
            st.session_state.uploader_key += 1
            st.rerun()

        st.divider()

        # ── Document management ───────────────────────────────────────
        st.markdown("#### Document Management")

        uploaded_files = st.file_uploader(
            "Upload documents or a folder ZIP  (PDF / TXT / DOCX / XLSX / PPTX / ZIP)",
            type=["pdf", "txt", "docx", "xlsx", "pptx", "zip"],
            accept_multiple_files=True,
            key=f"file_uploader_{st.session_state.uploader_key}",
        )

        MAX_FILE_SIZE_MB = 200

        upload_queue    = []
        duplicate_files = []
        oversized_files = []

        if uploaded_files:
            for file in uploaded_files:
                is_zip = file.name.lower().endswith(".zip")

                if not is_zip:
                    file_size_mb = file.size / (1024 * 1024)
                    if file_size_mb > MAX_FILE_SIZE_MB:
                        oversized_files.append((file.name, file_size_mb))
                        continue

                if not is_zip and file.name in st.session_state.known_files:
                    duplicate_files.append(file.name)
                    continue

                upload_queue.append(file)

        for name, size in oversized_files:
            st.error(f"{name}: Exceeds {MAX_FILE_SIZE_MB} MB limit.")
        for name in duplicate_files:
            st.warning(f"{name}: Already indexed.")

        if upload_queue:
            if st.button(f"Upload {len(upload_queue)} File(s)"):
                progress_bar = st.progress(0)
                status_text  = st.empty()

                aggregated = {
                    "source":              "direct",
                    "indexed":             [],
                    "skipped_duplicates":  [],
                    "skipped_unsupported": [],
                    "failed":              [],
                }

                # Form fields sent alongside files in the multipart request
                form_data = {
                    "persistent_storage": "true" if st.session_state.persistent_storage else "false",
                }
                if st.session_state.session_id:
                    form_data["session_id"] = st.session_state.session_id

                for i, file in enumerate(upload_queue):
                    status_text.text(f"Uploading {file.name}...")
                    files_payload = [
                        ("files", (file.name, file.getvalue(), file.type))
                    ]

                    try:
                        resp = post_files("/upload-docs", files_payload, data=form_data)

                        if resp.status_code == 200:
                            result = resp.json()
                            aggregated["indexed"].extend(result.get("indexed", []))
                            aggregated["skipped_duplicates"].extend(
                                result.get("skipped_duplicates", [])
                            )
                            aggregated["skipped_unsupported"].extend(
                                result.get("skipped_unsupported", [])
                            )
                            aggregated["failed"].extend(result.get("failed", []))

                            # If backend created a session_id for us, capture it
                            returned_session_id = result.get("session_id")
                            if returned_session_id and not st.session_state.session_id:
                                st.session_state.session_id = returned_session_id

                            for indexed_name in result.get("indexed", []):
                                st.session_state.known_files.add(indexed_name)

                        elif resp.status_code == 400:
                            err_msg = resp.json().get("detail", "Bad request")
                            aggregated["failed"].append({
                                "file":   file.name,
                                "reason": err_msg,
                            })
                        elif resp.status_code == 401:
                            st.session_state.pop("auth_token", None)
                            aggregated["failed"].append({
                                "file":   file.name,
                                "reason": "Auth error — please refresh the page.",
                            })
                        else:
                            aggregated["failed"].append({
                                "file":   file.name,
                                "reason": f"HTTP {resp.status_code}",
                            })

                    except Exception as e:
                        aggregated["failed"].append({
                            "file":   file.name,
                            "reason": str(e),
                        })

                    progress_bar.progress((i + 1) / len(upload_queue))

                st.session_state.last_upload_results = [aggregated]
                status_text.text("Processing complete.")
                st.session_state.uploader_key += 1
                st.rerun()

        st.divider()

        # ── Indexed documents list ────────────────────────────────────
        st.markdown("#### Indexed Documents")

        if not st.session_state.known_files:
            st.caption("No documents indexed yet.")
        else:
            for name in sorted(list(st.session_state.known_files)):
                display_name = name if len(name) <= 32 else name[:29] + "..."
                st.markdown(
                    f'<div class="doc-item">- {display_name}</div>',
                    unsafe_allow_html=True,
                )

        # ── Clear documents ───────────────────────────────────────────
        st.markdown("&nbsp;", unsafe_allow_html=True)
        st.caption("Removes documents and resets the conversation.")

        st.markdown('<div class="danger-zone">', unsafe_allow_html=True)
        if st.button("Clear All Documents", key="clear_all_btn"):
            try:
                # For ephemeral sessions pass session_id; for persistent, clear global
                clear_payload = {}
                if not st.session_state.persistent_storage and st.session_state.session_id:
                    clear_payload["session_id"] = st.session_state.session_id

                resp = post_json("/clear", clear_payload)
                if resp.ok:
                    st.session_state.chat_history  = []
                    st.session_state.known_files   = set()
                    st.session_state.session_id    = None
                    st.session_state.uploader_key += 1
                    st.success("System reset.")
                    st.rerun()
                else:
                    st.error("Failed to clear system.")
            except Exception:
                st.error("Backend connection failed.")
        st.markdown('</div>', unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # Chat input
    # ------------------------------------------------------------------
    user_query = st.chat_input("Ask a question based on uploaded documents")

    if user_query:
        st.chat_message("user").write(user_query)
        st.session_state.chat_history.append({
            "role":    "user",
            "content": user_query,
            "sources": None,
        })
        _handle_query(user_query, greeting_placeholder)