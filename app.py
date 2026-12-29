import io
import os
import pikepdf
import pymupdf
from pypdf import PdfReader
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import uvicorn

from main import (
    bookmark_to_dict,
    get_toc_from_gemini,
    add_dict_to_chromadb,
)
from llm_content_call import client  # Your Gemini genai.Client()

app = FastAPI(title="PDF Topic Explorer API")
templates = Jinja2Templates(directory="E:\\P2\\Python\\RAG_Model\\templates")

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Keeps track of the active ChromaDB vector store in memory
app_state = {"vector_store": None, "topics": []}


class AskRequest(BaseModel):
    topic: str
    question: str


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    """Serves your templates/index.html frontend."""
    return templates.TemplateResponse(
        request=request, name="index.html", context={}
    )

@app.post("/upload")
async def upload_pdf(pdf_file: UploadFile = File(...)):
    """Saves the uploaded PDF, extracts TOC/chapters, and indexes into ChromaDB."""
    if not pdf_file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid PDF file.")

    file_path = os.path.join(UPLOAD_DIR, pdf_file.filename)
    
    content = await pdf_file.read()
    with open(file_path, "wb") as f:
        f.write(content)

    # 1. Normalize PDF stream with pikepdf
    buffer = io.BytesIO()
    with pikepdf.open(file_path) as pdf:
        pdf.save(buffer, encryption=False, fix_metadata_version=False)
    buffer.seek(0)

    # 2. Extract TOC (Bookmarks first, Gemini fallback second)
    reader_toc = pymupdf.open(stream=buffer.getvalue(), filetype="pdf")
    bookmarks = reader_toc.get_toc(simple=False)

    if bookmarks:
        chapter_dict = bookmark_to_dict(reader_toc, bookmarks)
    else:
        reader = PdfReader(buffer)
        chapter_dict = get_toc_from_gemini(reader, file_path)

    if not chapter_dict:
        raise HTTPException(status_code=500, detail="Could not extract topics from PDF.")

    vector_store = add_dict_to_chromadb(chapter_dict)
    app_state["vector_store"] = vector_store
    app_state["topics"] = list(chapter_dict.keys())

    return {"topics": app_state["topics"]}

@app.post("/ask")
def ask_topic(payload: AskRequest):
    """Queries ChromaDB for the chosen topic and sends 1 single request to Gemini."""
    vector_store = app_state["vector_store"]
    if not vector_store:
        raise HTTPException(status_code=400, detail="No PDF indexed yet. Upload a PDF first.")

    results = vector_store.get(where={"topic": payload.topic})
    chunks = results.get("documents", [])
    if not chunks:
        raise HTTPException(status_code=404, detail=f"No content found for topic: {payload.topic}")

    context = "\n\n".join(chunks)[:30000]
    prompt = f"""
            You are analyzing the topic: "{payload.topic}".
            Answer the user's request.

            User Request: {payload.question}

            Content:
            {context}
        """
    # Single API call to Gemini
    response = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input=prompt,
        stream=False,
    )
    summary_text = getattr(response, "output_text", str(response))

    return {"summary": summary_text}


if __name__=="__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000)