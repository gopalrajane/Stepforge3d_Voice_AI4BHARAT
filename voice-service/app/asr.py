from transformers import AutoModel, pipeline
import torch
import soundfile as sf
import numpy as np
import torchaudio
import subprocess
import os
import uuid

print("Loading AI4Bharat IndicConformer ASR model... (this may take a few minutes the first time)")

model = AutoModel.from_pretrained("ai4bharat/indic-conformer-600m-multilingual", trust_remote_code=True)

print("ASR model loaded successfully!")

_en_asr = None

def _get_english_asr():
    global _en_asr
    if _en_asr is None:
        print("Loading English ASR model (whisper-base.en)...")
        _en_asr = pipeline("automatic-speech-recognition", model="openai/whisper-base.en", device=-1)
    return _en_asr

LANG_NAME_TO_CODE = {
    "hindi": "hi", "marathi": "mr", "tamil": "ta",
    "telugu": "te", "kannada": "kn", "bengali": "bn", "gujarati": "gu",
}

def _convert_to_wav(input_path: str) -> str:
    output_path = f"temp_converted_{uuid.uuid4().hex}.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", input_path, "-ar", "16000", "-ac", "1", output_path],
        check=True, capture_output=True
    )
    return output_path

def transcribe_audio(audio_path: str, expected_language: str = "hindi") -> dict:
    lang = expected_language.lower()
    if lang != "english" and lang not in LANG_NAME_TO_CODE:
        raise ValueError(f"Unsupported language: {expected_language}")

    converted_path = _convert_to_wav(audio_path)
    try:
        if lang == "english":
            en_pipe = _get_english_asr()
            text = str(en_pipe(converted_path)["text"]).strip()
        else:
            lang_code = LANG_NAME_TO_CODE[lang]
            audio_np, sr = sf.read(converted_path, dtype="float32")
            if audio_np.ndim > 1:
                audio_np = np.mean(audio_np, axis=1)

            wav = torch.from_numpy(audio_np).unsqueeze(0)

            target_sample_rate = 16000
            if sr != target_sample_rate:
                resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sample_rate)
                wav = resampler(wav)

            transcription = model(wav, lang_code, "ctc")
            text = str(transcription).strip()
    finally:
        if os.path.exists(converted_path):
            os.remove(converted_path)

    warning = None
    if not text or len(text) < 2:
        warning = "unclear_audio"

    return {
        "text": text,
        "detected_language": expected_language,
        "warning": warning
    }