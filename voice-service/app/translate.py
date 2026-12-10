import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import re
from app.glossary import split_protected, resolve_protected_term

MODEL_NAME = "facebook/nllb-200-distilled-600M"

print("Loading translation model... (this may take a minute the first time)")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

print("Translation model loaded successfully!")

LANGUAGE_CODES = {
    "english": "eng_Latn",
    "hindi": "hin_Deva",
    "marathi": "mar_Deva",
    "tamil": "tam_Taml",
    "telugu": "tel_Telu",
    "kannada": "kan_Knda",
    "bengali": "ben_Beng",
    "gujarati": "guj_Gujr",
}

def _translate_segment(text: str, src_code: str, tgt_code: str) -> str:
    tokenizer.src_lang = src_code
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(tgt_code),
            max_length=256,
            num_beams=5,
            no_repeat_ngram_size=2
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def translate_text(text: str, target_lang: str = "hindi", source_lang: str = "english") -> str:
    if source_lang.lower() == target_lang.lower():
        return text.strip()

    tgt_code = LANGUAGE_CODES.get(target_lang.lower())
    if not tgt_code:
        raise ValueError(f"Unsupported target language: {target_lang}")

    src_code = "eng_Latn" if source_lang.lower() == "english" else LANGUAGE_CODES.get(source_lang.lower())
    if not src_code:
        raise ValueError(f"Unsupported source language: {source_lang}")

    segments = split_protected(text)
    final_parts = []

    for segment_text, is_protected in segments:
        if is_protected:
            final_parts.append(resolve_protected_term(segment_text, target_lang))
        else:
            if segment_text.strip():
                translated = _translate_segment(segment_text, src_code, tgt_code)
                final_parts.append(translated.strip())
            else:
                final_parts.append(segment_text)

    result = " ".join(p for p in final_parts if p != "")
    result = re.sub(r"\s+", " ", result)
    result = re.sub(r"\s+([.,!?;:])", r"\1", result)
    result = re.sub(r"\.{2,}", ".", result)
    return result.strip()