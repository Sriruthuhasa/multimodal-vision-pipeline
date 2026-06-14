from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.routers import vision

app = FastAPI(
    title="Multimodal Vision Pipeline",
    description="GPT-4o Vision: OCR, image Q&A, PDF document understanding, structured extraction",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(vision.router)

@app.get("/health")
async def health(): return {"status": "ok"}
