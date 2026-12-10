import torch
from parler_tts import ParlerTTSForConditionalGeneration
from transformers import AutoTokenizer
import soundfile as sf

MODEL_NAME = "ai4bharat/indic-parler-tts"

print("Loading AI4Bharat Indic-Parler-TTS model... (this may take a few minutes the first time)")

device = "cuda" if torch.cuda.is_available() else "cpu"
model = ParlerTTSForConditionalGeneration.from_pretrained(MODEL_NAME).to(device)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
description_tokenizer = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)

print("TTS model loaded successfully!")

def synthesize_speech(text: str, output_path: str = "output.wav",
                       voice_description: str = "Divya's voice is clear and natural, speaking at a moderate pace with excellent audio quality and no background noise."):
    """
    Converts text into speech using AI4Bharat's Indic-Parler-TTS.
    IMPORTANT: this model requires a NAMED speaker in the description
    (e.g. Divya, Rohit) - it was trained this way, and generic
    descriptions without a name can produce poor quality output.
    """
    description_input_ids = description_tokenizer(voice_description, return_tensors="pt").to(device)
    prompt_input_ids = tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        generation = model.generate(
            input_ids=description_input_ids.input_ids,
            attention_mask=description_input_ids.attention_mask,
            prompt_input_ids=prompt_input_ids.input_ids,
            prompt_attention_mask=prompt_input_ids.attention_mask,
        )

    audio_arr = generation.cpu().numpy().squeeze()
    sf.write(output_path, audio_arr, model.config.sampling_rate)
    return output_path

# Quick test when this file is run directly
if __name__ == "__main__":
    sample_hindi = "कृपया मशीन शुरू करने से पहले दस्ताने पहनें और तेल के स्तर की जांच करें।"
    path = synthesize_speech(sample_hindi, "speech_to_speech_final.wav")
    print(f"Audio saved to: {path}")