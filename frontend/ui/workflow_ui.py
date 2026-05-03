import streamlit as st
from ui.shared import post_json, get_json, API_BASE, _auth_headers
import requests as _requests
from typing import Optional


# ------------------------------------------------------------------
# Image fetching — static files (/jobs/..., /outputs/...)
# These are served by StaticFiles middleware, no auth needed.
# ------------------------------------------------------------------

def _abs_url(relative_url: str) -> str:
    return f"{API_BASE}{relative_url}"


def _fetch_image(url: str):
    """Fetches image bytes server-side so Docker-internal hostnames resolve."""
    try:
        resp = _requests.get(url, timeout=10)
        if resp.ok:
            return resp.content
        return None
    except Exception:
        return None


# ------------------------------------------------------------------
# Report fetching — /report/{id} requires auth
# ------------------------------------------------------------------

def _fetch_report_bytes(report_id: str) -> Optional[bytes]:
    """
    Fetch the generated .docx report from GET /report/{report_id}.

    Uses get_json() so the Authorization header is included automatically.
    Returns raw bytes on success, None on any failure.
    """
    try:
        resp = get_json(f"/report/{report_id}")
        if resp.ok:
            return resp.content
        return None
    except Exception:
        return None


# ------------------------------------------------------------------
# Workflow history sidebar
# ------------------------------------------------------------------

def _render_history_sidebar() -> None:
    """
    Renders a compact past-runs panel in the sidebar.
    Calls GET /workflow/history (limit 15) and shows timestamp,
    dataset/model, and status for each run.
    """
    with st.sidebar:
        st.markdown("#### Past Workflow Runs")

        try:
            resp = get_json("/workflow/history", params={"limit": 15})
            if resp is None or not resp.ok:
                st.caption("Could not load history.")
                return

            runs = resp.json()
            if not runs:
                st.caption("No past runs yet.")
                return

            for run in runs:
                ts     = run.get("execution_timestamp", "")
                ts_fmt = ts[:16].replace("T", " ") if ts else "—"
                status = run.get("status", "unknown")
                ds     = run.get("dataset_name") or "?"
                mdl    = run.get("model_name")   or "?"
                mode   = run.get("execution_mode") or "?"
                badge  = (
                    "<span style='color:#2ecc71;font-weight:600;'>● OK</span>"
                    if status == "success"
                    else "<span style='color:#e74c3c;font-weight:600;'>● Fail</span>"
                )
                st.markdown(
                    f"<div style='font-size:0.78rem; padding:4px 0; "
                    f"border-bottom:1px solid #2D3F5555;'>"
                    f"{badge} &nbsp;<b>{ts_fmt}</b><br>"
                    f"<span style='color:#7A9BB5;'>{ds} / {mdl} &mdash; {mode}</span>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
        except Exception as e:
            st.caption(f"History unavailable: {e}")


# ------------------------------------------------------------------
# Main workflow UI
# ------------------------------------------------------------------

def render_workflow_ui():
    # ------------------------------------------------------------------
    # Persist last successful result across reruns (e.g. theme toggle)
    # ------------------------------------------------------------------
    if "last_workflow_result" not in st.session_state:
        st.session_state.last_workflow_result = None

    # Render history in the sidebar
    _render_history_sidebar()

    # ------------------------------------------------------------------
    # Main content
    # ------------------------------------------------------------------
    st.subheader("⚙️ Workflow Mode")

    st.markdown(
        """
        Enter the workflow configuration **in plain text**, following this format:

        ```
        dataset name - CELEBA
        model name - RESNET
        execution mode - white | black | both
        ```

        Optional fields (can be omitted — defaults shown):
        ```
        target variable - gender
        spurious attribute - age
        similarity - COSINE | EUCLIDEAN       (default: COSINE)
        explainer - LIME | SHAP | RISE        (default: LIME)
        ```

        Supported datasets: `CELEBA`, `VGGFACE2`, `DIGIFACE`  
        Supported models: `RESNET`, `FACENET`

        > **Note:** Black-box build mode runs a full pipeline
        > (embedding extraction → FAISS index → evaluation → LIME explanations).
        > This may take several minutes depending on dataset size.
        """
    )

    workflow_input_text = st.text_area(
        "Workflow Configuration",
        height=200,
        placeholder=(
            "dataset name - CELEBA\n"
            "model name - RESNET\n"
            "execution mode - black"
        ),
    )

    run_clicked = st.button("▶ Run Workflow")

    # ------------------------------------------------------------------
    # Handle button click
    # ------------------------------------------------------------------
    if run_clicked:
        if not workflow_input_text.strip():
            st.warning("Please provide workflow configuration before running.")
        else:
            with st.spinner(
                "Running workflow… Black-box build may take several minutes. "
                "Please keep this tab open."
            ):
                try:
                    resp = post_json("/workflow/", {"config_text": workflow_input_text})
                except Exception as e:
                    st.error("Failed to reach backend.")
                    st.code(str(e))
                    resp = None

            if resp is not None:
                if resp.status_code == 401:
                    st.session_state.pop("auth_token", None)
                    st.error("Session expired. Please refresh the page.")
                elif not resp.ok:
                    st.write("**Status Code:**", resp.status_code)
                    st.write("**Content-Type:**", resp.headers.get("Content-Type", "unknown"))
                    st.code(resp.text[:2000], language="html")
                else:
                    result = resp.json()
                    if result.get("error"):
                        st.error(result["error"])
                    else:
                        st.session_state.last_workflow_result = result
                        # Refresh history sidebar on success
                        st.session_state.pop("workflow_history_cache", None)

    # ------------------------------------------------------------------
    # Render last successful result (survives reruns)
    # ------------------------------------------------------------------
    if st.session_state.last_workflow_result is not None:
        _render_workflow_result(st.session_state.last_workflow_result)


# ------------------------------------------------------------------
# Result renderer
# ------------------------------------------------------------------

def _render_workflow_result(result: dict) -> None:
    st.success("Workflow completed successfully.")

    # ── Download button ───────────────────────────────────────────────
    if result.get("report_available") and result.get("report_id"):
        report_id    = result["report_id"]
        report_bytes = _fetch_report_bytes(report_id)

        if report_bytes:
            st.download_button(
                label     = "📥 Download Evaluation Report (.docx)",
                data      = report_bytes,
                file_name = "xai_evaluation_report.docx",
                mime      = (
                    "application/vnd.openxmlformats-officedocument"
                    ".wordprocessingml.document"
                ),
                help=(
                    "Download the full structured report including configuration, "
                    "metrics table, explainability visualisations, and LLM analysis."
                ),
            )
        else:
            st.caption(
                "⚠️ Report file could not be fetched from the server. "
                "The text report below is still available."
            )

    # ── White-box result ──────────────────────────────────────────────
    if result.get("white_box_result"):
        with st.expander("🔍 White-box Analysis", expanded=True):
            st.json(result["white_box_result"])

    # ── Black-box result ──────────────────────────────────────────────
    if result.get("black_box_result"):
        bb        = result["black_box_result"]
        bb_raw    = bb.get("raw_output") or {}
        bb_status = bb.get("status")

        with st.expander("📦 Black-box Analysis", expanded=True):
            if bb_status == "failure":
                st.error(f"Black-box pipeline failed: {bb.get('summary', '')}")
                if bb_raw.get("error"):
                    st.code(bb_raw["error"])
            else:
                _render_bb_success(bb_raw)

    # ── Plugin result ─────────────────────────────────────────────────
    if result.get("plugin_result"):
        pl        = result["plugin_result"]
        pl_raw    = pl.get("raw_output") or {}
        pl_status = pl.get("status")
        pl_name   = pl_raw.get("display_name", pl_raw.get("plugin_name", "Plugin"))

        with st.expander(f"🔌 Plugin: {pl_name}", expanded=True):
            if pl_status == "failure":
                st.error(f"Plugin pipeline failed: {pl.get('summary', '')}")
                if pl_raw.get("error"):
                    st.code(pl_raw["error"])
            else:
                _render_bb_success(pl_raw)

    # ── LLM Report ───────────────────────────────────────────────────
    if result.get("report"):
        with st.expander("📝 Workflow Report", expanded=True):
            report_content = result["report"]
            if "human_readable" in report_content:
                st.markdown(report_content["human_readable"])
            else:
                st.json(report_content)


# ------------------------------------------------------------------
# Black-box / plugin success renderer
# ------------------------------------------------------------------

def _render_bb_success(bb_raw: dict) -> None:
    # ---- Configuration summary ----
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Dataset",    bb_raw.get("dataset_name", "—"))
    col2.metric("Model",      bb_raw.get("model_name",   "—"))
    col3.metric("Similarity", bb_raw.get("similarity",   "—"))
    col4.metric("Explainer",  bb_raw.get("explainer",    "—"))

    st.divider()

    # ---- Retrieval metrics ----
    st.markdown("#### Retrieval Metrics")

    metrics_block = bb_raw.get("metrics", {})
    if "metrics" in metrics_block:
        metric_values = metrics_block["metrics"]
    else:
        metric_values = metrics_block

    if metric_values:
        _render_metrics(metric_values)
    else:
        st.caption("No metrics available — evaluation may not have run.")

    # ---- XAI Metrics ----
    xai_metrics = bb_raw.get("xai_metrics", {})
    if xai_metrics:
        st.divider()
        st.markdown("#### XAI Evaluation Metrics")
        for category, data in xai_metrics.items():
            if isinstance(data, dict) and "error" not in data:
                st.markdown(f"**{category.title()}**")
                cols = st.columns(min(len(data), 3))
                for col, (k, v) in zip(cols, data.items()):
                    col.metric(
                        k.replace("_", " ").title(),
                        f"{v:.4f}" if isinstance(v, float) else str(v),
                    )
            elif isinstance(data, dict) and "error" in data:
                st.caption(f"{category}: {data['error']}")

    st.divider()

    # ---- LIME / SHAP / RISE explanation images ----
    images = bb_raw.get("images", [])

    explainer_name = bb_raw.get("explainer", "Explainability")
    st.markdown(f"#### {explainer_name} Explanation Samples")

    if not images:
        st.caption(
            "No explanation images found. "
            "This can happen if the explainer did not complete before the build finished."
        )
        return

    st.caption(
        f"Showing {len(images)} image(s). "
        "Left: overlay (highlighted regions). "
        "Right: Importance heatmap (jet colormap — warm = high influence)."
    )

    for img in images:
        image_id    = img.get("image_id", "unknown")
        overlay_url = _abs_url(img["overlay_url"]) if img.get("overlay_url") else None
        heatmap_url = _abs_url(img["heatmap_url"]) if img.get("heatmap_url") else None

        st.markdown(f"**Image: `{image_id}`**")

        if overlay_url and heatmap_url:
            left, right = st.columns(2)
            with left:
                data = _fetch_image(overlay_url)
                if data:
                    st.image(data, caption="Overlay", width=300)
                else:
                    st.caption(f"⚠️ Could not load overlay — `{overlay_url}`")
            with right:
                data = _fetch_image(heatmap_url)
                if data:
                    st.image(data, caption="Importance Heatmap", width=300)
                else:
                    st.caption(f"⚠️ Could not load heatmap — `{heatmap_url}`")
        else:
            # SHAP / RISE — heatmap only (no overlay)
            if heatmap_url:
                data = _fetch_image(heatmap_url)
                if data:
                    st.image(data, caption="Importance Heatmap", width=300)
                else:
                    st.caption(f"⚠️ Could not load heatmap — `{heatmap_url}`")

        st.divider()


# ------------------------------------------------------------------
# Metrics dashboard helper
# ------------------------------------------------------------------

def _render_metrics(metric_values: dict) -> None:
    DISPLAY_LABELS = {
        "top1_accuracy":      ("Top-1 Accuracy",       True),
        "top5_accuracy":      ("Top-5 Accuracy",       True),
        "mrr":                ("Mean Reciprocal Rank", True),
        "self_top1_accuracy": ("Self Top-1 Accuracy",  True),
        "avg_top2_score":     ("Avg Top-2 Score",      False),
        "avg_similarity_gap": ("Avg Similarity Gap",   False),
    }

    known   = {k: v for k, v in metric_values.items() if k in DISPLAY_LABELS}
    unknown = {k: v for k, v in metric_values.items() if k not in DISPLAY_LABELS}

    if known:
        keys   = list(known.keys())
        chunks = [keys[i:i+3] for i in range(0, len(keys), 3)]
        for chunk in chunks:
            cols = st.columns(len(chunk))
            for col, key in zip(cols, chunk):
                label, is_accuracy = DISPLAY_LABELS[key]
                value = known[key]
                display_val = f"{value * 100:.2f}%" if is_accuracy else f"{value:.4f}"
                col.metric(label=label, value=display_val)

    if unknown:
        st.markdown("**Additional Metrics**")
        rows = [
            {"Metric": k, "Value": f"{v:.4f}" if isinstance(v, float) else str(v)}
            for k, v in unknown.items()
        ]
        st.table(rows)