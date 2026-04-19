"""
backend/api/report_routes.py

Provides a single GET endpoint to download a generated .docx report.

The report_id is the UUID stem of the filename stored in
backend/storage/reports/{report_id}.docx.

Security: report_id is sanitised to prevent path traversal.
"""

import os

from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import FileResponse

from backend.api.auth_middleware import get_current_user

from backend.services.report_builder import REPORTS_DIR

router = APIRouter()


@router.get("/report/{report_id}")
def download_report(
    report_id: str,
    user: dict = Depends(get_current_user),
) -> FileResponse:
    """
    Download a previously generated .docx evaluation report.

    Args:
        report_id: The UUID string returned in the workflow response
                   under the key ``report_id``.

    Returns:
        The .docx file as an attachment.

    Raises:
        400 if report_id contains path-traversal characters.
        404 if no report file exists for this report_id.
    """
    # Sanitise — reject any report_id that tries to traverse paths
    if any(c in report_id for c in ("/", "\\", "..", ":")):
        raise HTTPException(
            status_code=400,
            detail="Invalid report ID.",
        )

    file_path = os.path.join(REPORTS_DIR, f"{report_id}.docx")

    if not os.path.isfile(file_path):
        raise HTTPException(
            status_code=404,
            detail=f"Report '{report_id}' not found. "
                   "It may not have been generated yet, or may have expired.",
        )

    return FileResponse(
        path=file_path,
        media_type=(
            "application/vnd.openxmlformats-officedocument"
            ".wordprocessingml.document"
        ),
        filename=f"xai_evaluation_report_{report_id}.docx",
    )