import sys
sys.path.insert(0, "/home/ubuntu/.openmausbot/task-workspaces/11ff14b4-1135-4901-a61e-31bb5de011d6/eb87b5ad-7dc0-4f74-9c9d-390c06df722a/documind-ai/backend")
from fastapi.staticfiles import StaticFiles
from app.main import app
from fastapi.responses import FileResponse

FRONT = "/home/ubuntu/.openmausbot/task-workspaces/11ff14b4-1135-4901-a61e-31bb5de011d6/eb87b5ad-7dc0-4f74-9c9d-390c06df722a/documind-ai/frontend/dist"

@app.get("/{spa_path:path}", include_in_schema=False)
def spa(spa_path: str):
    import os
    f = os.path.join(FRONT, spa_path)
    if spa_path and os.path.isfile(f):
        return FileResponse(f)
    return FileResponse(os.path.join(FRONT, "index.html"))
