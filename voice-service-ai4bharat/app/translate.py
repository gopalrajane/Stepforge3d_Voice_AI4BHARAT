import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit.processor import IndicProcessor
from app.glossary import split_protected, resolve_protected_term
import re

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading AI4Bharat IndicTrans2 models... (this may take a few minutes the first time)")

# Model 1: English -> Indian language (used for Pipeline B)
EN_INDIC_MODEL = "ai4bharat/indictrans2-en-indic-dist-200M"
en_tokenizer = AutoTokenizer.from_pretrained(EN_INDIC_MODEL, trust_remote_code=True)
en_model = AutoModelForSeq2SeqLM.from_pretrained(EN_INDIC_MODEL, trust_remote_code=True, torch_dtype=torch.float32).to(DEVICE)

# Model 2: Indian language -> Indian language (used for Pipeline A, Speech-to-Speech)
INDIC_INDIC_MODEL = "ai4bharat/indictrans2-indic-indic-dist-320M"
indic_tokenizer = AutoTokenizer.from_pretrained(INDIC_INDIC_MODEL, trust_remote_code=True)
indic_model = AutoModelForSeq2SeqLM.from_pretrained(INDIC_INDIC_MODEL, trust_remote_code=True, torch_dtype=torch.float32).to(DEVICE)

ip = IndicProcessor(inference=True)

print("Translation models loaded successfully!")

LANG_TO_INDICTRANS_CODE = {
    "hindi": "hin_Deva", "marathi": "mar_Deva", "tamil": "tam_Taml",
    "telugu": "tel_Telu", "kannada": "kan_Knda", "bengali": "ben_Beng",
    "gujarati": "guj_Gujr",
}

def _translate_segment(text: str, src_code: str, tgt_code: str, tokenizer, model) -> str:
    batch = ip.preprocess_batch([text], src_lang=src_code, tgt_lang=tgt_code)
    inputs = tokenizer(
        batch, truncation=True, padding="longest",
        return_tensors="pt", return_attention_mask=True,
    ).to(DEVICE)

    with torch.no_grad():
        generated_tokens = model.generate(
            **inputs, use_cache=True, min_length=0,
            max_length=256, num_beams=5, num_return_sequences=1,
        )

    decoded = tokenizer.batch_decode(
        generated_tokens, skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )
    return ip.postprocess_batch(decoded, lang=tgt_code)[0]

def translate_text(text: str, target_lang: str = "hindi", source_lang: str = "english") -> str:
    """
    Translates text using the correct AI4Bharat model depending on direction:
    - English source -> uses the En-Indic model (Pipeline B)
    - Indian language source -> uses the Indic-Indic model (Pipeline A)
    Technical terms/numbers/part-codes are still protected via the glossary system.
    """
    tgt_code = LANG_TO_INDICTRANS_CODE.get(target_lang.lower())
    if not tgt_code:
        raise ValueError(f"Unsupported target language: {target_lang}")

    if source_lang.lower() == "english":
        src_code = "eng_Latn"
        tokenizer, model = en_tokenizer, en_model
    else:
        src_code = LANG_TO_INDICTRANS_CODE.get(source_lang.lower())
        if not src_code:
            raise ValueError(f"Unsupported source language: {source_lang}")
        tokenizer, model = indic_tokenizer, indic_model

    segments = split_protected(text)
    final_parts = []

    for segment_text, is_protected in segments:
        if is_protected:
            final_parts.append(resolve_protected_term(segment_text, target_lang))
        else:
            if segment_text.strip():
                translated = _translate_segment(segment_text, src_code, tgt_code, tokenizer, model)
                final_parts.append(translated.strip())
            else:
                final_parts.append(segment_text)

    result = " ".join(p for p in final_parts if p != "")
    result = re.sub(r"\s+", " ", result)
    result = re.sub(r"\s+([.,!?;:])", r"\1", result)
    result = re.sub(r"\.{2,}", ".", result)
    return result.strip()

# Quick test when this file is run directly
if __name__ == "__main__":
    sample_en = "Install part number FL-789, tighten the M10 bolt to 55 Nm, check the gap is within 0.5mm."
    result_en = translate_text(sample_en, "hindi", source_lang="english")
    print(f"English->Hindi: {result_en}")

    sample_mr = "कृपया मशीन सुरू करण्यापूर्वी हातमोजे घाला आणि तेलाची पातळी तपासा."
    result_mr = translate_text(sample_mr, "hindi", source_lang="marathi")
    print(f"Marathi->Hindi: {result_mr}")