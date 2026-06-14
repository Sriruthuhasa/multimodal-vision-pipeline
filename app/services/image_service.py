"""Core vision service — base64 encoding, image preprocessing, GPT-4o vision calls."""
import base64, io, asyncio
from pathlib import Path
from openai import AsyncOpenAI
from PIL import Image
from app.config import settings

client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

def encode_image_bytes(image_bytes: bytes, max_dim: int = 2048) -> tuple[str, str]:
    """Resize if needed and return base64 + mime_type."""
    img = Image.open(io.BytesIO(image_bytes))
    mime = Image.MIME.get(img.format, "image/jpeg")
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format=img.format or "JPEG")
    return base64.b64encode(buf.getvalue()).decode(), mime

async def describe_image(image_bytes: bytes, prompt: str = "Describe this image in detail.") -> str:
    b64, mime = encode_image_bytes(image_bytes)
    r = await client.chat.completions.create(
        model=settings.VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "high"}},
                {"type": "text", "text": prompt},
            ]
        }],
        max_tokens=1024,
    )
    return r.choices[0].message.content

async def extract_text_from_image(image_bytes: bytes) -> dict:
    """OCR via GPT-4o vision — returns structured text blocks."""
    b64, mime = encode_image_bytes(image_bytes)
    r = await client.chat.completions.create(
        model=settings.VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "high"}},
                {"type": "text", "text": """Extract ALL text from this image. Return JSON:
{
  "full_text": "all extracted text",
  "blocks": [{"type": "heading|paragraph|table|code|label", "text": "..."}],
  "language": "detected language",
  "confidence": 0.0-1.0
}"""}
            ]
        }],
        response_format={"type": "json_object"},
        max_tokens=2048,
    )
    import json
    return json.loads(r.choices[0].message.content)

async def answer_image_question(image_bytes: bytes, question: str) -> dict:
    """Visual Q&A with evidence extraction."""
    b64, mime = encode_image_bytes(image_bytes)
    r = await client.chat.completions.create(
        model=settings.VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "high"}},
                {"type": "text", "text": f"""Answer this question about the image: {question}

Return JSON:
{{
  "answer": "direct answer",
  "evidence": "what in the image supports this answer",
  "confidence": 0.0-1.0,
  "cannot_determine": false
}}"""}
            ]
        }],
        response_format={"type": "json_object"},
        max_tokens=512,
    )
    import json
    return json.loads(r.choices[0].message.content)

async def compare_images(image_bytes_a: bytes, image_bytes_b: bytes, aspect: str = "differences") -> str:
    """Compare two images side by side."""
    b64a, mimea = encode_image_bytes(image_bytes_a)
    b64b, mimeb = encode_image_bytes(image_bytes_b)
    r = await client.chat.completions.create(
        model=settings.VISION_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mimea};base64,{b64a}"}},
                {"type": "image_url", "image_url": {"url": f"data:{mimeb};base64,{b64b}"}},
                {"type": "text", "text": f"Compare these two images focusing on: {aspect}. Be specific and detailed."}
            ]
        }],
        max_tokens=1024,
    )
    return r.choices[0].message.content
