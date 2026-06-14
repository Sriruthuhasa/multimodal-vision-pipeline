<div align="center">

# 👁️ Multimodal Vision Pipeline

### GPT-4o Document Intelligence & Visual Understanding API

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com)
[![OpenAI](https://img.shields.io/badge/GPT--4o-Vision-412991?style=for-the-badge&logo=openai)](https://openai.com)
[![PyMuPDF](https://img.shields.io/badge/PyMuPDF-PDF-red?style=for-the-badge)](https://pymupdf.readthedocs.io)

**A production-ready multimodal AI API leveraging GPT-4o Vision for OCR, visual Q&A, image comparison, and full PDF document understanding with structured JSON extraction.**

</div>

---

## ✨ Capabilities

| Endpoint | Input | Output |
|----------|-------|--------|
| `POST /vision/describe` | Image + prompt | Natural language description |
| `POST /vision/ocr` | Image | Structured text blocks + language detection |
| `POST /vision/qa` | Image + question | Answer + evidence + confidence |
| `POST /vision/compare` | 2 Images + aspect | Detailed side-by-side comparison |
| `POST /vision/pdf/extract` | PDF | Per-page: headings, tables, figures, key facts |
| `POST /vision/pdf/summarize` | PDF | Executive summary + entities + action items |

## 🏗️ Pipeline

```
Image / PDF Upload
        │
        ▼
Image Preprocessing (Pillow)
  - Auto-resize to 2048px max
  - JPEG optimization
  - Base64 encoding
        │
        ▼
GPT-4o Vision API
  - "high" detail mode for OCR/extraction
  - "auto" detail for summaries
  - Structured JSON response format
        │
        ▼
Parsed + Validated Response
  (JSON Schema enforced via response_format)
```

## 🚀 Quick Start

```bash
git clone https://github.com/Sriruthuhasa/multimodal-vision-pipeline
cd multimodal-vision-pipeline
cp .env.example .env  # add OPENAI_API_KEY
docker compose up -d

# OCR an image
curl -X POST http://localhost:8000/vision/ocr \
  -F "file=@invoice.jpg"

# Q&A on image
curl -X POST http://localhost:8000/vision/qa \
  -F "file=@chart.png" \
  -F "question=What is the highest value in the chart?"

# PDF extraction
curl -X POST http://localhost:8000/vision/pdf/extract \
  -F "file=@report.pdf"
```

## 📄 License

MIT
