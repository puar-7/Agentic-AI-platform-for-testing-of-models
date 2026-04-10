from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
import os

router = APIRouter(prefix="/report", tags=["Reports"])

REPORTS_DIR = "backend/storage/reports"

@router.get("/{report_id}")
async def download_report(report_id: str):
    """
    Downloads a generated .docx report.
    """
    # PHASE 1 STUB: Return a 404 so we know the route works but is inactive
    raise HTTPException(
        status_code=404, 
        detail="Report generation not yet active."
    )
    
    # --- Future Phase Implementation ---
    # file_path = os.path.join(REPORTS_DIR, report_id)
    # if not os.path.exists(file_path):
    #     raise HTTPException(status_code=404, detail="Report not found")
    # 
    # return FileResponse(
    #     path=file_path, 
    #     filename=report_id, 
    #     media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    # )