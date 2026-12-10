import asyncio
import os
import subprocess
import threading
import uuid
import edge_tts

VOICES = {
    "english":  {"female": "en-IN-NeerjaNeural",   "male": "en-IN-PrabhatNeural"},
    "hindi":    {"female": "hi-IN-SwaraNeural",    "male": "hi-IN-MadhurNeural"},
    "marathi":  {"female": "mr-IN-AarohiNeural",   "male": "mr-IN-ManoharNeural"},
    "tamil":    {"female": "ta-IN-PallaviNeural",  "male": "ta-IN-ValluvarNeural"},
    "telugu":   {"female": "te-IN-ShrutiNeural",   "male": "te-IN-MohanNeural"},
    "kannada":  {"female": "kn-IN-SapnaNeural",    "male": "kn-IN-GaganNeural"},
    "bengali":  {"female": "bn-IN-TanishaaNeural", "male": "bn-IN-BashkarNeural"},
    "gujarati": {"female": "gu-IN-DhwaniNeural",   "male": "gu-IN-NiranjanNeural"},
}

VOICE_PRESETS = {
    "female":      ("female", "+0%"),
    "male":        ("male",   "+0%"),
    "female_slow": ("female", "-15%"),
    "male_slow":   ("male",   "-15%"),
}


def _run_async(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    result = {}
    def runner():
        result["value"] = asyncio.run(coro)
    t = threading.Thread(target=runner)
    t.start()
    t.join()
    return result.get("value")


async def _generate_mp3(text: str, voice_id: str, rate: str, mp3_path: str):
    communicate = edge_tts.Communicate(text=text, voice=voice_id, rate=rate)
    await communicate.save(mp3_path)


def synthesize_speech(
    text: str,
    language: str = "hindi",
    output_path: str = "output.wav",
    voice: str = "female",
):
    lang = language.lower()
    if lang not in VOICES:
        raise ValueError(f"Unsupported language: {language}")

    gender, rate = VOICE_PRESETS.get(voice.lower(), VOICE_PRESETS["female"])
    voice_id = VOICES[lang][gender]

    temp_mp3 = f"temp_tts_{uuid.uuid4().hex}.mp3"
    try:
        _run_async(_generate_mp3(text, voice_id, rate, temp_mp3))
        subprocess.run(
            ["ffmpeg", "-y", "-i", temp_mp3, "-ar", "24000", "-ac", "1", output_path],
            check=True,
            capture_output=True,
        )
    finally:
        if os.path.exists(temp_mp3):
            os.remove(temp_mp3)

    return output_path