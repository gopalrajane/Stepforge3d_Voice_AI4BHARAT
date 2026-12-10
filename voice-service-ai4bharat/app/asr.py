from transformers import AutoModel
import torch
import torchaudio
import soundfile as sf
import numpy as np

print("Loading AI4Bharat IndicConformer ASR model... (this may take a few minutes the first time)")

model = AutoModel.from_pretrained("ai4bharat/indic-conformer-600m-multilingual", trust_remote_code=True)

print("ASR model loaded successfully!")

LANG_CODE_MAP = {
    "hindi": "hi", "marathi": "mr", "tamil": "ta",
    "telugu": "te", "kannada": "kn", "bengali": "bn", "gujarati": "gu",
}

def transcribe_audio(audio_path: str, language: str = "marathi", decoding: str = "ctc") -> dict:
    """
    Transcribes audio using AI4Bharat's IndicConformer.
    Uses soundfile (not torchaudio.load) to read audio, since torchaudio's
    newer default backend (torchcodec) has installation issues on Windows.
    """
    lang_code = LANG_CODE_MAP.get(language.lower())
    if not lang_code:
        raise ValueError(f"Unsupported language: {language}")

    audio_np, sr = sf.read(audio_path, dtype="float32")
    if audio_np.ndim > 1:
        audio_np = np.mean(audio_np, axis=1)  # convert stereo to mono

    wav = torch.from_numpy(audio_np).unsqueeze(0)  # shape: (1, samples)

    target_sample_rate = 16000
    if sr != target_sample_rate:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=target_sample_rate)
        wav = resampler(wav)

    transcription = model(wav, lang_code, decoding)
    return {"text": str(transcription), "language": language}

# Quick test when this file is run directly
if __name__ == "__main__":
    result = transcribe_audio("marathi_natural_test.wav", language="marathi")
    print(f"Transcribed text: {result['text']}")