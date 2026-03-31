from fastapi import APIRouter, Request
import shutil
import os

router = APIRouter()

def clear_directory_contents(dir_path: str):
    """Deletes all files and subfolders inside a directory without deleting the directory itself."""
    if not os.path.exists(dir_path):
        return
        
    for filename in os.listdir(dir_path):
        file_path = os.path.join(dir_path, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path) # Delete file
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path) # Delete subfolder
        except Exception as e:
            print(f"Failed to delete {file_path}. Reason: {e}")

@router.post("/clear")
def clear_all(request: Request):
    # Empty the folders instead of deleting the mounted folders themselves
    clear_directory_contents("backend/storage/uploads")
    clear_directory_contents("backend/storage/index")

    # This ensures the chatbot forgets the documents IMMEDIATELY
    if hasattr(request.app.state, "document_store"):
        request.app.state.document_store.reset()
        
    return {"message": "All documents and index cleared"}
