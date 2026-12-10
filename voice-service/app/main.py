from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from app.translate import translate_text
from app.tts import synthesize_speech
from app.asr import transcribe_audio
from app.documents import (
    file_kind, extract_text, DocumentError,
    MAX_FILE_MB, MAX_PDF_PAGES, MAX_TEXT_CHARS,
)
import subprocess
import uuid
import os
import shutil
import hashlib
import time

# ---- Audio / video limits (change these numbers if your guide wants different ones) ----
MAX_AUDIO_MB = 25
MAX_AUDIO_SECONDS = 60

app = FastAPI(title="StepForge3D Voice Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Translation-Time", "X-Tts-Time", "X-Total-Time", "X-Cached"],
)

os.makedirs("generated_audio", exist_ok=True)
os.makedirs("uploaded_audio", exist_ok=True)
os.makedirs("uploaded_documents", exist_ok=True)


def get_media_duration(path):
    """Length in seconds of an audio/video file (uses ffprobe, installed with ffmpeg).
    Returns None if it cannot be read."""
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, check=True, timeout=30,
        )
        return float(result.stdout.strip())
    except Exception:
        return None


@app.get("/")
def read_root():
    return {"message": "StepForge3D Voice Service is running!"}


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/limits")
def get_limits():
    """The web page reads these numbers, so they are always the same as the server's."""
    return {
        "max_text_chars": MAX_TEXT_CHARS,
        "max_doc_mb": MAX_FILE_MB,
        "max_pdf_pages": MAX_PDF_PAGES,
        "max_audio_mb": MAX_AUDIO_MB,
        "max_audio_seconds": MAX_AUDIO_SECONDS,
    }


class TranslateRequest(BaseModel):
    text: str
    target_lang: str = "hindi"


@app.post("/translate")
def translate(request: TranslateRequest):
    translated = translate_text(request.text, request.target_lang)
    return {
        "original_text": request.text,
        "target_lang": request.target_lang,
        "translated_text": translated,
    }


class SynthesizeRequest(BaseModel):
    text: str
    language: str = "hindi"
    voice: str = "female"

@app.post("/synthesize")
def synthesize(request: SynthesizeRequest):
    filename = f"audio_{uuid.uuid4().hex}.wav"
    output_path = os.path.join("generated_audio", filename)
    synthesize_speech(request.text, request.language, output_path, voice=request.voice)
    return FileResponse(output_path, media_type="audio/wav", filename=filename)


class GenerateAudioRequest(BaseModel):
    text: str
    target_lang: str = "hindi"
    voice: str = "female"


def _cache_key(text: str, target_lang: str, voice: str = "female") -> str:
    raw = f"{text.strip().lower()}|{target_lang.lower()}|{voice.lower()}"
    return hashlib.md5(raw.encode()).hexdigest()


@app.post("/generate-audio")
def generate_audio(request: GenerateAudioRequest):
    """Pipeline B: English text -> translated text -> spoken audio.
    Identical text + language requests reuse the saved file."""
    text = request.text.strip()
    if not text:
        return JSONResponse(status_code=400, content={
            "error": "empty_text",
            "message": "Please enter some text.",
        })
    if len(text) > MAX_TEXT_CHARS:
        return JSONResponse(status_code=400, content={
            "error": "text_too_long",
            "message": f"The text is {len(text)} characters long. The limit is {MAX_TEXT_CHARS} characters. "
                       "Please shorten it or split it into separate steps.",
        })

    cache_id = _cache_key(text, request.target_lang, request.voice)
    cached_path = os.path.join("generated_audio", f"cache_{cache_id}.wav")

    if os.path.exists(cached_path):
        return FileResponse(
            cached_path, media_type="audio/wav", filename=f"cache_{cache_id}.wav",
            headers={"X-Translation-Time": "0.00", "X-Tts-Time": "0.00",
                     "X-Total-Time": "0.00", "X-Cached": "true"},
        )

    start = time.time()
    translated_text = translate_text(text, request.target_lang)
    translation_time = time.time() - start

    start = time.time()
    synthesize_speech(translated_text, request.target_lang, cached_path, voice=request.voice)
    tts_time = time.time() - start

    return FileResponse(
        cached_path, media_type="audio/wav", filename=f"cache_{cache_id}.wav",
        headers={
            "X-Translation-Time": f"{translation_time:.2f}",
            "X-Tts-Time": f"{tts_time:.2f}",
            "X-Total-Time": f"{translation_time + tts_time:.2f}",
            "X-Cached": "false",
        },
    )


@app.post("/extract-text")
def extract_text_from_file(file: UploadFile = File(...)):
    """Reads the text out of a PDF, Word, text file or image so it can be
    checked and then turned into speech with /generate-audio."""
    kind = file_kind(file.filename)
    if kind == "old_word":
        return JSONResponse(status_code=400, content={
            "error": "unsupported_file",
            "message": "Old Word files (.doc) aren't supported. Please save it as .docx and upload again.",
        })
    if kind not in ("pdf", "image", "docx", "text"):
        return JSONResponse(status_code=400, content={
            "error": "unsupported_file",
            "message": "Please upload a PDF, Word (.docx), text (.txt) or image file. "
                       "Audio and video files go in the Speech -> Speech section.",
        })

    ext = os.path.splitext(file.filename)[1].lower()
    path = os.path.join("uploaded_documents", f"doc_{uuid.uuid4().hex}{ext}")
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        if os.path.getsize(path) > MAX_FILE_MB * 1024 * 1024:
            return JSONResponse(status_code=400, content={
                "error": "file_too_large",
                "message": f"This file is too large. Please upload a file under {MAX_FILE_MB} MB.",
            })
        result = extract_text(path, kind)
    except DocumentError as e:
        return JSONResponse(status_code=400, content={
            "error": "document_error",
            "message": str(e),
        })
    finally:
        if os.path.exists(path):
            os.remove(path)

    message = "Text extracted. Please check it before generating audio."
    if result["truncated"]:
        message = (f"The text was longer than {MAX_TEXT_CHARS} characters, so only the "
                   "first part was kept. Please check it before generating audio.")

    return {"filename": file.filename, "kind": kind, "message": message, **result}


@app.post("/speech-to-speech")
def speech_to_speech(
    audio: UploadFile = File(...),
    source_lang: str = Form(...),
    target_lang: str = Form(...),
    voice: str = Form("female"),
):
    """Pipeline A: spoken audio -> translated spoken audio.
    IndicConformer needs the language specified, so we trust the dropdown."""
    kind = file_kind(audio.filename)
    if kind in ("pdf", "image", "docx", "text", "old_word"):
        return JSONResponse(status_code=400, content={
            "error": "wrong_file_type",
            "message": "This looks like a document or an image, not audio or video. "
                       "Use the file upload in the Text -> Speech section to read text from it.",
        })
    if kind == "unknown":
        return JSONResponse(status_code=400, content={
            "error": "unsupported_file",
            "message": "This file type isn't supported. Please upload an audio or video file "
                       "(.wav, .mp3, .m4a, .mp4, etc.).",
        })

    original_ext = os.path.splitext(audio.filename)[1] or ".wav"
    input_path = os.path.join("uploaded_audio", f"input_{uuid.uuid4().hex}{original_ext}")
    with open(input_path, "wb") as f:
        shutil.copyfileobj(audio.file, f)

    size_mb = os.path.getsize(input_path) / (1024 * 1024)
    if size_mb > MAX_AUDIO_MB:
        os.remove(input_path)
        return JSONResponse(status_code=400, content={
            "error": "file_too_large",
            "message": f"This file is {size_mb:.0f} MB. The limit is {MAX_AUDIO_MB} MB.",
        })

    duration = get_media_duration(input_path)
    if duration is not None and duration > MAX_AUDIO_SECONDS:
        os.remove(input_path)
        return JSONResponse(status_code=400, content={
            "error": "audio_too_long",
            "message": f"This file is {duration:.0f} seconds long. The limit is {MAX_AUDIO_SECONDS} seconds.",
        })

    transcription = transcribe_audio(input_path, expected_language=source_lang)

    if transcription["warning"] == "unclear_audio":
        return JSONResponse(status_code=400, content={
            "error": "unclear_audio",
            "message": "We couldn't understand the audio clearly. Please speak clearly and try again.",
        })

    translated_text = translate_text(transcription["text"], target_lang, source_lang=source_lang)

    output_filename = f"speech_{uuid.uuid4().hex}.wav"
    output_path = os.path.join("generated_audio", output_filename)
    synthesize_speech(translated_text, target_lang, output_path, voice=voice)

    return FileResponse(output_path, media_type="audio/wav", filename=output_filename)