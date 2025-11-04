from fastapi import FastAPI, UploadFile, File, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
import os
import asyncio
from transcriber import process_audio, listar_transcricoes, get_status, get_process
import uuid


app = FastAPI()

@app.get("/")
async def home():
    print('HF_TOKEN', os.getenv("HF_TOKEN"))
    return FileResponse("templates/index.html")

@app.post("/upload/")
async def upload_audio(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    save_path = f"temp/{file.filename}"
    with open(save_path, "wb") as f:
        f.write(await file.read())

    job_id = str(uuid.uuid4())

    background_tasks.add_task(process_audio, save_path, job_id)
    return {"message": "Arquivo recebido e em processamento", "filename": file.filename, "job_id": job_id}

@app.get("/status/")
async def status():
    transcricoes = listar_transcricoes()
    return JSONResponse({"transcricoes": transcricoes})

@app.get("/poll_status/{job_id}")
async def poll_status(job_id:str):
    status = get_status(job_id)
    return JSONResponse(status)

@app.get("/download/{filename}")
async def download(filename: str):
    file_path = os.path.join("transcricoes", filename)
    if os.path.exists(file_path):
        return FileResponse(file_path, media_type="text/plain", filename=filename)
    return JSONResponse({"error": "Arquivo não encontrado"}, status_code=404)

@app.get("/poll_process/")
async def poll_process():
    status = get_process()
    return JSONResponse(status)
