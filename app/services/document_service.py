"""PDF/document understanding — page-by-page vision analysis with structured extraction."""
import asyncio, io
from openai import AsyncOpenAI
from app.config import settings
from app.services.image_service import encode_image_bytes

try:
    import fitz  # PyMuPDF
    HAS_PYMUPDF = True
except ImportError:
    HAS_PYMUPDF = False

client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

async def pdf_to_images(pdf_bytes: bytes) -> list[bytes]:
    """Convert PDF pages to images using PyMuPDF."""
    if not HAS_PYMUPDF:
        raise RuntimeError("PyMuPDF not installed")
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = []
    for i, page in enumerate(doc):
        if i >= settings.MAX_PDF_PAGES:
            break
        mat = fitz.Matrix(2, 2)  # 2x zoom for quality
        pix = page.get_pixmap(matrix=mat)
        pages.append(pix.tobytes("jpeg"))
    return pages

async def extract_document_structure(pdf_bytes: bytes) -> dict:
    """Extract structured content from a PDF — title, sections, tables, key facts."""
    pages = await pdf_to_images(pdf_bytes)
    page_contents = []
    for i, page_bytes in enumerate(pages):
        b64, mime = encode_image_bytes(page_bytes)
        r = await client.chat.completions.create(
            model=settings.VISION_MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "high"}},
                    {"type": "text", "text": f"""Extract page {i+1} content as JSON:
{{
  "page": {i+1},
  "headings": [],
  "paragraphs": [],
  "tables": [{{"headers": [], "rows": []}}],
  "figures": [{{"caption": "", "description": ""}}],
  "key_facts": []
}}"""}
                ]
            }],
            response_format={"type": "json_object"},
            max_tokens=2048,
        )
        import json
        try:
            page_contents.append(json.loads(r.choices[0].message.content))
        except:
            page_contents.append({"page": i+1, "raw": r.choices[0].message.content})
    return {"total_pages": len(pages), "pages": page_contents}

async def summarize_document(pdf_bytes: bytes) -> dict:
    """Generate executive summary + key insights from a document."""
    pages = await pdf_to_images(pdf_bytes[:3])  # first 3 pages for speed
    content_msgs = []
    for page_bytes in pages:
        b64, mime = encode_image_bytes(page_bytes)
        content_msgs.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "auto"}})
    content_msgs.append({"type": "text", "text": """Analyze this document and return JSON:
{
  "title": "document title",
  "document_type": "report|contract|research|invoice|other",
  "executive_summary": "2-3 paragraph summary",
  "key_points": ["point 1", ...],
  "action_items": ["action 1", ...],
  "entities": {"people": [], "organizations": [], "dates": [], "amounts": []}
}"""})
    r = await client.chat.completions.create(
        model=settings.VISION_MODEL,
        messages=[{"role": "user", "content": content_msgs}],
        response_format={"type": "json_object"},
        max_tokens=2048,
    )
    import json
    return json.loads(r.choices[0].message.content)
