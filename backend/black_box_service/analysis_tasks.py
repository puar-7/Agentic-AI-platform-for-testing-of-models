"""
backend/black_box_service/analysis_tasks.py

Celery task for executing analysis modules.

Analysis jobs use their own isolated jobs/{job_id}/ directory, but unlike
the legacy black-box pipeline they do not depend on os.chdir() or the
shared data symlink helper from backend.black_box_service.tasks.
"""

import os
import sys
import re
import logging
# ------------------------------------------------------------------
# PATH HACK — ensures imports work when run by Celery worker
# ------------------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
core_dir    = os.path.abspath(os.path.join(current_dir, "..", "black_box_core"))
if core_dir not in sys.path:
    sys.path.insert(0, core_dir)

import backend.analysis  # triggers module registration
from backend.celery_app import celery_app
from backend.analysis.registry import AnalysisModuleRegistry
from backend.services.analysis_report_builder import AnalysisReportBuilder

logger = logging.getLogger(__name__)
JOBS_BASE_DIR = os.path.abspath("./backend/storage/shared_workspace/jobs")


def _create_analysis_workspace(job_id: str) -> str:
    workspace = os.path.join(JOBS_BASE_DIR, job_id)
    os.makedirs(workspace, exist_ok=True)
    return workspace

def _generate_llm_analysis(results: dict, module_name: str) -> str:
    """
    Calls the configured LLM to generate an analytical summary of the
    spurious correlation results. Returns empty string on any failure.
    """
    try:
        import json
        from langchain_core.messages import HumanMessage, SystemMessage
        from backend.llm.hf_client import get_llm

        context = json.dumps(results, indent=2, default=str)[:6000]

        system_prompt = (
            "You are an XAI researcher specialising in face recognition systems. "
            "Analyse the following spurious correlation pipeline results and provide "
            "a structured assessment."
        )

        human_prompt = (
            "Analyse the results below and produce a structured report with "
            "these sections:\n\n"
            "**1. Spurious Reliance Assessment**\n"
            "Interpret the counterfactual gap and localization ratio. "
            "Which model/explainer pair shows the strongest causal alignment? "
            "What does this imply about how the model makes similarity decisions?\n\n"
            "**2. Region-Level Observations**\n"
            "Which spurious regions (hair, glasses, beard, etc.) attracted "
            "the most attribution mass relative to the causal face region? "
            "What failure risk does this create in deployment scenarios?\n\n"
            "**3. Recommendations**\n"
            "Propose 2 to 4 specific, actionable next steps to reduce spurious "
            "reliance for the architectures evaluated in this run.\n\n"
            f"Pipeline Results:\n{context}"
        )

        llm = get_llm()
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt),
        ])

        # Strip any <think>...</think> blocks (reasoning models)
        content = re.sub(
            r"<think>.*?</think>", "", response.content, flags=re.DOTALL
        ).strip()

        return content

    except Exception as exc:
        logger.error(
            f"[AnalysisTask] LLM analysis failed (non-fatal): "
            f"{type(exc).__name__}: {exc}"
        )
        return ""

@celery_app.task(
    bind=True,
    name="analysis.run_module",
    max_retries=0,
    track_started=True,
)
def run_analysis_module(
    self,
    module_name: str,
    config: dict,
    user_id: str,
) -> dict:
    """
    Execute a registered analysis module.

    Args:
        module_name: Name slug of the module to run.
        config: Module-specific configuration dict.
        user_id: ID of the user who triggered the run.

    Returns:
        Dict containing the results and report_path.
    """
    job_id = self.request.id
    
    self.update_state(
        state="PROGRESS",
        meta={"step": f"Initializing module: {module_name}"}
    )

    print(f"[Task:{job_id}] Starting analysis module: {module_name}")

    # 1. Fetch module from registry
    module = AnalysisModuleRegistry.get_module(module_name)
    if not module:
        raise ValueError(f"Module '{module_name}' is not registered.")

    # 2. Setup isolated workspace
    workspace_dir = _create_analysis_workspace(job_id)
    print(f"[Task:{job_id}] Workspace: {workspace_dir}")

    # 3. Define progress callback for the module to use
    def progress_callback(step: str, meta: dict = None):
        state_meta = {"step": step}
        if meta:
            state_meta.update(meta)
        self.update_state(state="PROGRESS", meta=state_meta)

    # 4. Run the module (heavy computation)
    try:
        results = module.run(
            workspace_dir=workspace_dir,
            config=config,
            progress_callback=progress_callback
        )
    except Exception as exc:
        print(f"[Task:{job_id}] Module execution failed: {exc}")
        raise

    # ------------------------------------------------------------------
    # FIX (Issue #2): Sync analysis module outputs to storage backend.
    # Mirrors the sync logic in tasks.py for the main black-box pipeline.
    # When STORAGE_BACKEND=local this is a no-op (files already in place).
    # When STORAGE_BACKEND=minio this uploads results, images, etc.
    # Non-fatal: a sync failure must never mark the task as FAILED.
    # ------------------------------------------------------------------
    try:
        from backend.services.storage_sync import sync_job_outputs_to_storage
        synced = sync_job_outputs_to_storage(
            job_id=job_id,
            workspace_dir=workspace_dir,
        )
        if synced > 0:
            print(f"[Task:{job_id}] Synced {synced} output files to storage backend")
    except Exception as exc:
        print(
            f"[Task:{job_id}] WARNING: Storage sync failed (non-fatal): "
            f"{type(exc).__name__}: {exc}"
        )

    # Step 2 — LLM analysis (non-fatal)
    self.update_state(
        state="PROGRESS",
        meta={"step": "Generating LLM analysis..."}
    )
    llm_text = _generate_llm_analysis(results, module_name)
    if llm_text:
        # Inject into summary so it flows into both DB and report
        if "summary" not in results or not isinstance(results["summary"], dict):
            results["summary"] = {}
        results["summary"]["llm_analysis"] = llm_text
        print(f"[Task:{job_id}] LLM analysis generated ({len(llm_text)} chars)")
    else:
        print(f"[Task:{job_id}] LLM analysis skipped or failed — continuing")

    # Step 3 — Report generation (now with explicit error logging)
    self.update_state(
        state="PROGRESS",
        meta={"step": "Building report..."}
    )
    report_path = None
    try:
        report_data = module.get_report_data(results)

        # Inject LLM section into the report if we got one
        if llm_text:
            report_data.setdefault("sections", []).append({
                "heading": "LLM Analytical Assessment",
                "type": "text",
                "data": llm_text,
            })

        builder = AnalysisReportBuilder()
        report_path = builder.build(report_data, job_id, module_name)
        print(f"[Task:{job_id}] Report saved: {report_path}")

        # --------------------------------------------------------------
        # FIX (Issue #3): Sync analysis report to storage backend.
        # Mirrors sync_report_to_storage() call in report_builder.py.
        # When STORAGE_BACKEND=local this is a no-op.
        # When STORAGE_BACKEND=minio this uploads the .docx so it's
        # downloadable via presigned URLs.
        # --------------------------------------------------------------
        try:
            from backend.services.storage_sync import sync_report_to_storage
            sync_report_to_storage(report_path)
        except Exception as sync_exc:
            logger.warning(
                f"[Task:{job_id}] Report storage sync failed (non-fatal): "
                f"{type(sync_exc).__name__}: {sync_exc}"
            )

    except Exception as exc:
        # Log the full traceback so you can debug without manual repro
        logger.exception(
            f"[Task:{job_id}] Report generation failed — "
            f"{type(exc).__name__}: {exc}"
        )
        # report_path stays None; task still returns results

    print(f"[Task:{job_id}] Completed: {module_name}")

    return {
        "results": results,
        "report_path": report_path,
    }