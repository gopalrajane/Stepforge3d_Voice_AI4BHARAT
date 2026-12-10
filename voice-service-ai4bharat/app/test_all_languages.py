from app.translate import translate_text
from app.tts import synthesize_speech
import os

os.makedirs("test_outputs_ai4bharat", exist_ok=True)

sample_text = "Install part number FL-789, tighten the M10 bolt to 55 Nm, check the gap is within 0.5mm."

languages = ["hindi", "marathi", "tamil", "telugu", "kannada", "bengali", "gujarati"]

for lang in languages:
    print(f"\n--- {lang.upper()} ---")
    try:
        translated = translate_text(sample_text, lang)
        print(f"Translated: {translated}")

        output_path = f"test_outputs_ai4bharat/{lang}_output.wav"
        synthesize_speech(translated, output_path)
        print(f"Audio saved: {output_path}")
    except Exception as e:
        print(f"FAILED for {lang}: {e}")

print("\nAll languages tested!")