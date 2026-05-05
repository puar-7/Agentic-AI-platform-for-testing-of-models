"""
frontend/ui/analysis_ui.py

Changes:
    - _render_history: View button now actually displays the run by fetching
      its status and calling _render_result. Previously set viewing_job_id
      but nothing read it.
    - render_analysis_ui: reads viewing_job_id from session_state and renders
      that run's result when a View button is clicked.
    - _poll_until_done: job_id is stored in session_state BEFORE polling
      begins, so even if Streamlit times out the user can re-check via the
      history panel.
    - Added "Check Status" button so users can resume polling after a timeout
      without re-submitting the job.
"""

import time
import streamlit as st
from ui.shared import get_json, post_json, API_BASE, _auth_headers
import requests as _requests
from typing import Optional, Dict, Any


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _fetch_image(url: str):
    """Fetch image bytes from a /jobs/... URL via the backend."""
    try:
        resp = _requests.get(f"{API_BASE}{url}", timeout=10)
        if resp.ok:
            return resp.content
    except Exception:
        pass
    return None


def _fetch_modules():
    try:
        resp = get_json("/analysis/modules")
        if resp and resp.ok:
            return resp.json()
    except Exception:
        pass
    return []


def _fetch_status(job_id: str) -> Optional[Dict]:
    try:
        resp = get_json(f"/analysis/status/{job_id}")
        if resp and resp.ok:
            return resp.json()
    except Exception:
        pass
    return None


def _fetch_history():
    try:
        resp = get_json("/analysis/history")
        if resp and resp.ok:
            return resp.json()
    except Exception:
        pass
    return []


def _fetch_report_bytes(job_id: str) -> Optional[bytes]:
    try:
        resp = get_json(f"/analysis/report/{job_id}")
        if resp and resp.ok:
            return resp.content
    except Exception:
        pass
    return None


# ------------------------------------------------------------------
# Config form builder — driven by module's input_schema
# ------------------------------------------------------------------

def _render_config_form(module_def: Dict) -> Dict[str, Any]:
    schema          = module_def.get("input_schema", {})
    properties      = schema.get("properties", {})
    required_fields = schema.get("required", [])
    config          = {}

    for field_name, field_schema in properties.items():
        field_type  = field_schema.get("type", "string")
        description = field_schema.get("description", "")
        default     = field_schema.get("default")
        is_required = field_name in required_fields

        label = field_name.replace("_", " ").title()
        if is_required:
            label += " *"

        if field_type == "string":
            value = st.text_input(
                label,
                value=str(default) if default is not None else "",
                help=description,
                key=f"analysis_field_{field_name}",
            )
            if value:
                config[field_name] = value

        elif field_type == "integer":
            value = st.number_input(
                label,
                value=int(default) if default is not None else 1,
                min_value=1,
                step=1,
                help=description,
                key=f"analysis_field_{field_name}",
            )
            config[field_name] = int(value)

        elif field_type == "array":
            items_default = default or []
            default_str   = ", ".join(str(x) for x in items_default)
            value = st.text_input(
                label,
                value=default_str,
                help=f"{description} (comma-separated)",
                key=f"analysis_field_{field_name}",
            )
            if value.strip():
                config[field_name] = [
                    v.strip() for v in value.split(",") if v.strip()
                ]

        elif field_type == "boolean":
            value = st.toggle(
                label,
                value=bool(default) if default is not None else False,
                help=description,
                key=f"analysis_field_{field_name}",
            )
            config[field_name] = value

    return config


# ------------------------------------------------------------------
# Status polling with live updates
# ------------------------------------------------------------------

def _poll_until_done(job_id: str) -> Optional[Dict]:
    """
    Polls /analysis/status/{job_id} every 5 seconds.
    Returns the final status dict when a terminal state is reached.
    """
    status_placeholder   = st.empty()
    progress_placeholder = st.empty()

    max_polls     = 720   # 1 hour at 5s interval
    poll_interval = 5

    for _ in range(max_polls):
        poll_data = _fetch_status(job_id)
        if poll_data is None:
            status_placeholder.warning("Lost connection to backend. Retrying...")
            time.sleep(poll_interval)
            continue

        status   = poll_data.get("status", "UNKNOWN")
        progress = poll_data.get("progress") or {}
        step     = progress.get("step", "")

        if status in ("PENDING", "STARTED"):
            status_placeholder.info(f"⏳ Status: {status}")
            if step:
                progress_placeholder.caption(f"Step: {step}")

        elif status == "PROGRESS":
            status_placeholder.info("🔄 Running...")
            if step:
                progress_placeholder.caption(f"Step: {step}")

        elif status == "SUCCESS":
            status_placeholder.success("✅ Completed.")
            progress_placeholder.empty()
            return poll_data

        elif status == "FAILURE":
            status_placeholder.error(
                f"❌ Failed: {poll_data.get('error', 'Unknown error')}"
            )
            progress_placeholder.empty()
            return poll_data

        time.sleep(poll_interval)

    status_placeholder.warning(
        "⏱ Streamlit timed out waiting — your job is still running in the background. "
        "Use the **Check Status** button below to resume."
    )
    return None


# ------------------------------------------------------------------
# Result renderer
# ------------------------------------------------------------------

def _render_result(result_data: Dict) -> None:
    result = result_data.get("result") or {}
    job_id = result_data.get("job_id", "")

    # ── Report download ───────────────────────────────────────────
    report_bytes = _fetch_report_bytes(job_id)
    if report_bytes:
        st.download_button(
            label="📥 Download Analysis Report (.docx)",
            data=report_bytes,
            file_name=f"analysis_report_{job_id[:8]}.docx",
            mime=(
                "application/vnd.openxmlformats-officedocument"
                ".wordprocessingml.document"
            ),
        )
    else:
        st.caption("Report file not yet available.")

    # ── Summary ───────────────────────────────────────────────────
    summary = result.get("summary", {})
    if not summary:
        st.json(result)
        return

    # ── Stats header ─────────────────────────────────────────────
    pairs_req  = result.get("pairs_requested",  "?")
    pairs_proc = result.get("pairs_processed",  "?")
    pairs_skip = result.get("pairs_skipped",    "?")
    c1, c2, c3 = st.columns(3)
    c1.metric("Pairs Requested",  pairs_req)
    c2.metric("Pairs Processed",  pairs_proc)
    c3.metric("Pairs Skipped",    pairs_skip)

    st.divider()

    # ── Per-model summary ─────────────────────────────────────────
    per_model = summary.get("per_model_summary", [])
    if per_model:
        st.markdown("#### Per-Model Summary")
        st.dataframe(per_model, use_container_width=True)

    # ── Region breakdown ──────────────────────────────────────────
    region_breakdown = summary.get("region_breakdown", [])
    if region_breakdown:
        with st.expander("Region-Level Breakdown"):
            st.dataframe(region_breakdown, use_container_width=True)

    # ── Attribute distribution ────────────────────────────────────
    attr_dist = summary.get("attribute_distribution", [])
    if attr_dist:
        with st.expander("Attribute Distribution"):
            st.dataframe(attr_dist, use_container_width=True)

    # ── LLM analytical assessment ─────────────────────────────────
    llm_analysis = summary.get("llm_analysis", "")
    if llm_analysis:
        with st.expander("🤖 LLM Analytical Assessment", expanded=True):
            st.markdown(llm_analysis)

    # ── Conclusion ────────────────────────────────────────────────
    conclusion = summary.get("conclusion", "")
    if conclusion:
        st.markdown("#### Conclusion")
        st.markdown(conclusion)

    # ── Visualizations ────────────────────────────────────────────
    visuals = summary.get("visualizations", [])
    if visuals:
        with st.expander(f"Visualizations ({len(visuals)} groups)"):
            for group in visuals:
                st.markdown(f"**{group.get('title', '')}**")
                images = group.get("images", [])
                if not images:
                    st.caption("No images in this group.")
                    continue
                cols = st.columns(min(len(images), 2))
                for col, img_item in zip(cols, images):
                    url     = img_item.get("url", "")
                    caption = img_item.get("caption", "")
                    if url:
                        img_bytes = _fetch_image(url)
                        if img_bytes:
                            col.image(img_bytes, caption=caption, width=300)
                        else:
                            col.caption(f"[Could not load: {caption}]")
                    else:
                        col.caption(f"[No URL for: {caption}]")


# ------------------------------------------------------------------
# History panel
# ------------------------------------------------------------------

def _render_history():
    history = _fetch_history()
    if not history:
        st.caption("No past runs.")
        return

    for run in history[:10]:
        ts     = (run.get("created_at") or "")[:16].replace("T", " ")
        status = run.get("status",      "?")
        module = run.get("module_name", "?")
        job_id = run.get("job_id",      "")
        badge  = (
            "✅" if status == "SUCCESS"
            else ("❌" if status == "FAILURE" else "⏳")
        )
        st.markdown(
            f"<div style='font-size:0.8rem; padding:3px 0; "
            f"border-bottom:1px solid #2D3F5544;'>"
            f"{badge} <b>{ts}</b> &mdash; {module}</div>",
            unsafe_allow_html=True,
        )
        # Only show View for completed runs
        if status == "SUCCESS" and job_id:
            if st.button("View", key=f"view_run_{job_id}"):
                # Fetch the full result and store it so render_analysis_ui displays it
                fetched = _fetch_status(job_id)
                if fetched:
                    st.session_state.analysis_result   = fetched
                    st.session_state.analysis_job_id   = job_id
                    st.session_state.viewing_job_id    = job_id


# ------------------------------------------------------------------
# Main render function
# ------------------------------------------------------------------

def render_analysis_ui():
    if "analysis_job_id"  not in st.session_state:
        st.session_state.analysis_job_id  = None
    if "analysis_result"  not in st.session_state:
        st.session_state.analysis_result  = None
    if "viewing_job_id"   not in st.session_state:
        st.session_state.viewing_job_id   = None

    # History sidebar
    with st.sidebar:
        st.divider()
        st.markdown("#### Analysis History")
        _render_history()

    st.subheader("🔬 Analysis Mode")

    # Fetch available modules
    modules = _fetch_modules()
    if not modules:
        st.error(
            "No analysis modules available. "
            "Check that MongoDB is connected and the backend is running."
        )
        return

    module_names   = [m["name"] for m in modules]
    module_display = {m["name"]: m["display_name"] for m in modules}
    module_map     = {m["name"]: m for m in modules}

    selected_name   = st.selectbox(
        "Select Analysis Module",
        options=module_names,
        format_func=lambda n: module_display.get(n, n),
    )
    selected_module = module_map[selected_name]

    st.caption(selected_module.get("description", ""))
    st.divider()

    # Config form
    st.markdown("#### Configuration")
    config = _render_config_form(selected_module)

    run_clicked = st.button("▶ Run Analysis")

    if run_clicked:
        if not config:
            st.warning("Please fill in at least the required fields.")
        else:
            with st.spinner("Submitting job..."):
                resp = post_json("/analysis/run", {
                    "module_name": selected_name,
                    "config":      config,
                })

            if resp is None or not resp.ok:
                error_detail = (
                    resp.json().get("detail", resp.text)
                    if resp else "No response from backend"
                )
                st.error(f"Submission failed: {error_detail}")
            else:
                job_data = resp.json()
                job_id   = job_data.get("job_id")
                # Store job_id BEFORE polling so it survives a timeout
                st.session_state.analysis_job_id  = job_id
                st.session_state.analysis_result  = None
                st.session_state.viewing_job_id   = None
                st.info(f"Job submitted. ID: `{job_id}`")

                # Poll inline until done
                final = _poll_until_done(job_id)
                if final:
                    st.session_state.analysis_result = final

    # ── Check Status button — shown when we have a job but no result yet ──
    # Lets users resume after a Streamlit timeout without re-submitting.
    pending_job_id = st.session_state.analysis_job_id
    has_result     = st.session_state.analysis_result is not None
    if pending_job_id and not has_result:
        st.info(f"Pending job: `{pending_job_id}`")
        if st.button("🔄 Check Status"):
            with st.spinner("Checking..."):
                poll_data = _fetch_status(pending_job_id)
            if poll_data:
                status = poll_data.get("status", "?")
                if status == "SUCCESS":
                    st.session_state.analysis_result = poll_data
                    st.rerun()
                elif status == "FAILURE":
                    st.error(f"Job failed: {poll_data.get('error', 'Unknown')}")
                else:
                    step = (poll_data.get("progress") or {}).get("step", "")
                    st.info(f"Still running — status: {status}" + (f" | {step}" if step else ""))

    # ── Render result (from new run, history View click, or Check Status) ──
    if st.session_state.analysis_result is not None:
        st.divider()
        _render_result(st.session_state.analysis_result)