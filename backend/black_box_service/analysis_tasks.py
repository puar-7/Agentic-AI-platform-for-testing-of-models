"""
backend/black_box_service/analysis_tasks.py

Celery task for executing analysis modules.

Follows the same workspace isolation pattern as the black_box pipeline:
Each task gets a dedicated jobs/{job_id}/ directory to guarantee
thread safety when os.chdir() is used by underlying legacy code.
"""

import os
import sys

# ------------------------------------------------------------------
# PATH HACK — ensures imports work when run by Celery worker
# ------------------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
core_dir    = os.path.abspath(os.path.join(current_dir, "..", "black_box_core"))
if core_dir not in sys.path:
    sys.path.insert(0, core_dir)

from backend.celery_app import celery_app
from backend.analysis.registry import AnalysisModuleRegistry
from backend.services.analysis_report_builder import AnalysisReportBuilder

# Need the same workspace setup helper as the main pipeline
from backend.black_box_service.tasks import _setup_job_workspace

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

    # 2. Setup isolated workspace (creates jobs/{job_id}/ and data symlink)
    workspace_dir = _setup_job_workspace(job_id)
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

    # 5. Generate report
    self.update_state(state="PROGRESS", meta={"step": "Generating report..."})
    try:
        report_data = module.get_report_data(results)
        builder = AnalysisReportBuilder()
        report_path = builder.build(report_data, job_id, module_name)
    except Exception as exc:
        print(f"[Task:{job_id}] Report generation failed: {exc}")
        report_path = None

    print(f"[Task:{job_id}] Completed analysis module: {module_name}")

    return {
        "results": results,
        "report_path": report_path
    }
