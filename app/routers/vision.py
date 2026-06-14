from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from app.services.image_service import describe_image, extract_text_from_image, answer_image_question, compare_images
from app.services.document_service import extract_document_structure, summarize_document

router = APIRouter(prefix="/vision", tags=["Vision"])

@router.post("/describe")
async def describe(file: UploadFile = File(...), prompt: str = Form("Describe this image in detail.")):
    data = await file.read()
    return {"description": await describe_image(data, prompt)}

@router.post("/ocr")
async def ocr(file: UploadFile = File(...)):
    data = await file.read()
    return await extract_text_from_image(data)

@router.post("/qa")
async def visual_qa(file: UploadFile = File(...), question: str = Form(...)):
    data = await file.read()
    return await answer_image_question(data, question)

@router.post("/compare")
async def compare(
    file_a: UploadFile = File(...),
    file_b: UploadFile = File(...),
    aspect: str = Form("differences"),
):
    a, b = await file_a.read(), await file_b.read()
    return {"comparison": await compare_images(a, b, aspect)}

@router.post("/pdf/extract")
async def pdf_extract(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(400, "Only PDF files supported")
    data = await file.read()
    return await extract_document_structure(data)

@router.post("/pdf/summarize")
async def pdf_summarize(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(400, "Only PDF files supported")
    data = await file.read()
    return await summarize_document(data)
