"""Phase 0: Indic + Hinglish Tokenizer Fertility Benchmark for 12.5 Hz Inner Monologue.

Measures tokens/word, tokens/char, and estimated token emission rate at conversational
speech speed (2.5 words/sec ≈ 150 wpm) against the prativak 12.5 Hz (80 ms) tick ceiling.

Uses only `huggingface_hub` + `tokenizers` (no PyTorch required).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

# Parallel conversational sentences covering EN, EN-IN, Hinglish, and 9 major Indic languages.
# Mix of assistant replies, casual turn-taking, numbers, and domain phrasing.
CORPUS: dict[str, list[str]] = {
    "en": [
        "Hey, wait a second, could you explain how that works in simpler terms?",
        "Yes, sure! The train leaves at six thirty in the morning from platform four.",
        "Hmm, okay, I understand what you mean, let me check the calendar right now.",
        "Sorry to interrupt, but I think we forgot to include the tax in that total.",
        "No problem at all, take your time and let me know whenever you are ready.",
    ],
    "en-IN": [
        "Actually I will be reaching the office in fifteen minutes only, please wait.",
        "Can you send the invoice on WhatsApp once the payment is done today?",
        "Arre no worries, we can shift the meeting to tomorrow evening after six.",
        "My UPI transaction is stuck as pending since morning, what should I do?",
        "Let us grab a quick chai near the metro station before heading back home.",
    ],
    "hi-en": [
        "Haan bhai, bilkul tension mat lo, main abhi check karke batata hoon.",
        "Achha ek minute ruko, mera net thoda slow chal raha hai isliye call cut gaya.",
        "Kal subah das baje meeting rakhte hain, sabko calendar invite bhej diya hai.",
        "Yaar yeh phone battery bahut jaldi drain ho rahi hai, charger laana padega.",
        "Theek hai samajh gaya, main payment confirm hone ke baad receipt forward kar dunga.",
    ],
    "hi": [
        "अरे एक मिनट रुकिए, क्या आप इसे थोड़ा और आसान भाषा में समझा सकते हैं?",
        "हाँ बिल्कुल, ट्रेन सुबह साढ़े छह बजे प्लेटफॉर्म नंबर चार से छूटेगी।",
        "ठीक है मैं समझ गया, अभी कैलेंडर देखकर आपको तुरंत बताता हूँ।",
        "माफ़ कीजिए बीच में बोलने के लिए, शायद हमने कुल राशि में कर जोड़ना छोड़ दिया।",
        "कोई बात नहीं, आप आराम से देख लीजिए और जब तैयार हों तो बता दीजिए।",
    ],
    "bn": [
        "আরে এক মিনিট দাঁড়ান, আপনি কি এটা একটু সহজ ভাষায় বুঝিয়ে বলতে পারবেন?",
        "হ্যাঁ অবশ্যই, ট্রেনটি সকাল সাড়ে ছয়টায় চার নম্বর প্ল্যাটফর্ম থেকে ছাড়বে।",
        "ঠিক আছে আমি বুঝতে পেরেছি, এখনই ক্যালেন্ডার দেখে আপনাকে জানাচ্ছি।",
        "মাঝখানে কথা বলার জন্য দুঃখিত, বোধহয় আমরা মোট হিসাবে কর যোগ করতে ভুলে গেছি।",
        "কোনো সমস্যা নেই, আপনি সময় নিয়ে দেখে নিন, তৈরি হলে আমাকে বলবেন।",
    ],
    "ta": [
        "ஒரு நிமிஷம் இருங்க, இதை இன்னும் கொஞ்சம் எளிமையாக விளக்க முடியுமா?",
        "ஆமாம் கண்டிப்பாக, ரயில் காலை ஆறரை மணிக்கு நான்காவது நடைமேடையிலிருந்து புறப்படும்.",
        "சரி புரிஞ்சது, இப்பவே காலண்டர் பார்த்து உங்களுக்கு உடனே சொல்றேன்.",
        "நடுவுல குறுக்கிட்டதுக்கு மன்னிக்கவும், மொத்த தொகையில வரியை சேர்க்க மறந்துட்டோம் போல.",
        "பரவாயில்லை, நீங்க நிதானமாக பார்த்துட்டு தயாரானதும் சொல்லுங்க.",
    ],
    "te": [
        "ఒక్క నిమిషం ఆగండి, దీన్ని ఇంకొంచెం సులభంగా వివరించగలరా?",
        "అవును తప్పకుండా, రైలు ఉదయం ఆరున్నరకు నాలుగో ప్లాట్‌ఫారమ్ నుండి బయలుదేరుతుంది.",
        "సరే నాకు అర్థమైంది, ఇప్పుడే క్యాలెండర్ చూసి మీకు చెబుతాను.",
        "మధ్యలో అడ్డుపడినందుకు క్షమించండి, మొత్తం మొత్తంలో పన్ను కలపడం మర్చిపోయాము.",
        "పర్వాలేదు, మీరు నిదానంగా చూసి సిద్ధమైనప్పుడు నాకు చెప్పండి.",
    ],
    "mr": [
        "अरे एक मिनिट थांबा, तुम्ही हे जरा सोप्या भाषेत समजावून सांगू शकाल का?",
        "हो नक्कीच, गाडी सकाळी साडेसहा वाजता फलाट क्रमांक चारवरून सुटेल.",
        "ठीक आहे मला समजलं, आत्ताच कॅलेंडर बघून तुम्हाला लगेच सांगतो.",
        "मध्येच बोलल्याबद्दल माफ करा, बहुतेक आपण एकूण रकमेत कर जोडायचा विसरलो.",
        "काही हरकत नाही, तुम्ही शांतपणे बघा आणि तयार झाल्यावर सांगा.",
    ],
    "gu": [
        "અરે એક મિનિટ ઊભા રહો, શું તમે આને થોડી સરળ ભાષામાં સમજાવી શકશો?",
        "હા ચોક્કસ, ટ્રેન સવારે સાડા છ વાગ્યે પ્લેટફોર્મ નંબર ચાર પરથી ઉપડશે.",
        "સારું હું સમજી ગયો, અત્યારે જ કેલેન્ડર જોઈને તમને જણાવું છું.",
        "વચ્ચે બોલવા બદલ માફ કરજો, કદાચ આપણે કુલ રકમમાં કર ઉમેરવાનું ભૂલી ગયા.",
        "કંઈ વાંધો નહીં, તમે શાંતિથી જોઈ લો અને તૈયાર થાવ એટલે કહેજો.",
    ],
    "kn": [
        "ಒಂದು ನಿಮಿಷ ಇರಿ, ಇದನ್ನು ಇನ್ನೂ ಸ್ವಲ್ಪ ಸರಳವಾಗಿ ವಿವರಿಸಬಹುದಾ?",
        "ಹೌದು ಖಂಡಿತ, ರೈಲು ಬೆಳಿಗ್ಗೆ ಆರುವರೆಗೆ ನಾಲ್ಕನೇ ಪ್ಲಾಟ್‌ಫಾರ್ಮ್‌ನಿಂದ ಹೊರಡುತ್ತದೆ.",
        "ಸರಿ ನನಗೆ ಅರ್ಥವಾಯಿತು, ಈಗಲೇ ಕ್ಯಾಲೆಂಡರ್ ನೋಡಿ ನಿಮಗೆ ಹೇಳುತ್ತೇನೆ.",
        "ಮಧ್ಯೆ ಮಾತನಾಡಿದಕ್ಕೆ ಕ್ಷಮಿಸಿ, ಒಟ್ಟು ಮೊತ್ತದಲ್ಲಿ ತೆರಿಗೆ ಸೇರಿಸಲು ಮರೆತುಬಿಟ್ಟಿದ್ದೇವೆ.",
        "ಪರವಿಲ್ಲ, ನೀವು ನಿಧಾನವಾಗಿ ನೋಡಿ ಸಿದ್ಧವಾದ ಮೇಲೆ ನನಗೆ ತಿಳಿಸಿ.",
    ],
    "ml": [
        "ഒരു നിമിഷം നിൽക്കൂ, ഇത് കുറച്ചുകൂടി ലളിതമായി പറഞ്ഞുതരാമോ?",
        "അതെ തീർച്ചയായും, ട്രെയിൻ രാവിലെ ആറരയ്ക്ക് നാലാം പ്ലാറ്റ്‌ഫോമിൽ നിന്ന് പുറപ്പെടും.",
        "ശരി മനസ്സിലായി, ഞാൻ ഇപ്പോൾ തന്നെ കലണ്ടർ നോക്കി നിങ്ങളെ അറിയിക്കാം.",
        "ഇടയ്ക്ക് കയറി സംസാരിച്ചതിന് ക്ഷമിക്കണം, ആകെ തുകയിൽ നികുതി ചേർക്കാൻ മറന്നു.",
        "കുഴപ്പമില്ല, നിങ്ങൾ സാവധാനം നോക്കിയിട്ട് തയ്യാറാകുമ്പോൾ പറഞ്ഞാൽ മതി.",
    ],
    "pa": [
        "ਓਏ ਇੱਕ ਮਿੰਟ ਰੁਕੋ, ਕੀ ਤੁਸੀਂ ਇਸਨੂੰ ਥੋੜ੍ਹਾ ਹੋਰ ਸੌਖੀ ਭਾਸ਼ਾ ਵਿੱਚ ਸਮਝਾ ਸਕਦੇ ਹੋ?",
        "ਹਾਂ ਬਿਲਕੁਲ, ਗੱਡੀ ਸਵੇਰੇ ਸਾਢੇ ਛੇ ਵਜੇ ਪਲੇਟਫਾਰਮ ਨੰਬਰ ਚਾਰ ਤੋਂ ਚੱਲੇਗੀ।",
        "ਠੀਕ ਹੈ ਮੈਂ ਸਮਝ ਗਿਆ, ਹੁਣੇ ਕੈਲੰਡਰ ਵੇਖ ਕੇ ਤੁਹਾਨੂੰ ਦੱਸਦਾ ਹਾਂ।",
        "ਵਿੱਚ ਬੋਲਣ ਲਈ ਮੁਆਫ਼ ਕਰਨਾ, ਸ਼ਾਇਦ ਅਸੀਂ ਕੁੱਲ ਰਕਮ ਵਿੱਚ ਟੈਕਸ ਜੋੜਨਾ ਭੁੱਲ ਗਏ।",
        "ਕੋਈ ਗੱਲ ਨਹੀਂ, ਤੁਸੀਂ ਆਰਾਮ ਨਾਲ ਵੇਖ ਲਓ ਅਤੇ ਜਦੋਂ ਤਿਆਰ ਹੋਵੋ ਦੱਸ ਦਿਓ।",
    ],
}

DEFAULT_MODELS = [
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-1.7B",
    "LiquidAI/LFM3-1.7B-Base",
    "google/gemma-3-1b-it",
    "sarvamai/sarvam-1",
]

TICK_HZ = 12.5
CONV_WPS = 2.5  # ~150 words per minute natural conversational speech
FAST_WPS = 3.0  # ~180 wpm fast Indic/English speech


def _compile_if_needed(tok: Any) -> Any:
    # tokenizers >= 1.0 requires calling .compile() to get encode/token_to_id methods
    return tok.compile() if hasattr(tok, "compile") else tok


def load_tokenizer(repo_id_or_path: str) -> tuple[Any | None, str | None]:
    p = Path(repo_id_or_path)
    if p.is_file():
        return _compile_if_needed(Tokenizer.from_file(str(p))), None
    if p.is_dir() and (p / "tokenizer.json").is_file():
        return _compile_if_needed(Tokenizer.from_file(str(p / "tokenizer.json"))), None
    try:
        path = hf_hub_download(repo_id=repo_id_or_path, filename="tokenizer.json")
        return _compile_if_needed(Tokenizer.from_file(path)), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def evaluate_tokenizer(tok: Tokenizer) -> dict[str, Any]:
    per_lang: dict[str, Any] = {}
    unk_id = tok.token_to_id("<unk>")
    for lang, sentences in CORPUS.items():
        words = 0
        chars = 0
        tokens = 0
        unks = 0
        sent_fertilities: list[float] = []
        for s in sentences:
            enc = tok.encode(s, add_special_tokens=False)
            n_tok = len(enc.ids)
            n_words = len(s.split())
            n_chars = len(s)
            words += n_words
            chars += n_chars
            tokens += n_tok
            if unk_id is not None:
                unks += sum(1 for tid in enc.ids if tid == unk_id)
            sent_fertilities.append(n_tok / max(1, n_words))
        tpw = tokens / max(1, words)
        tpc = tokens / max(1, chars)
        est_tps_conv = tpw * CONV_WPS
        est_tps_fast = tpw * FAST_WPS
        per_lang[lang] = {
            "tokens": tokens,
            "words": words,
            "chars": chars,
            "unk_count": unks,
            "tok_per_word": round(tpw, 3),
            "tok_per_word_std": round(statistics.pstdev(sent_fertilities), 3),
            "tok_per_char": round(tpc, 3),
            "est_tok_s_150wpm": round(est_tps_conv, 2),
            "est_tok_s_180wpm": round(est_tps_fast, 2),
            "fits_12_5hz_150wpm": est_tps_conv <= TICK_HZ,
            "fits_12_5hz_180wpm": est_tps_fast <= TICK_HZ,
        }
    indic_langs = ["hi", "bn", "ta", "te", "mr", "gu", "kn", "ml", "pa"]
    mean_indic_tpw = sum(per_lang[l]["tok_per_word"] for l in indic_langs) / len(indic_langs)
    return {
        "vocab_size": tok.get_vocab_size(),
        "mean_indic_tok_per_word": round(mean_indic_tpw, 3),
        "mean_en_hi_hinglish_tpw": round(
            (per_lang["en"]["tok_per_word"] + per_lang["en-IN"]["tok_per_word"] + per_lang["hi-en"]["tok_per_word"] + per_lang["hi"]["tok_per_word"]) / 4,
            3,
        ),
        "languages": per_lang,
    }


def render_markdown(results: dict[str, Any]) -> str:
    models = [m for m, r in results.items() if "error" not in r]
    if not models:
        return "No models successfully evaluated."
    header = "| Lang | " + " | ".join(f"`{m}` tok/w (tok/s@150)" for m in models) + " |"
    sep = "| :--- | " + " | ".join("---:" for _ in models) + " |"
    rows = [header, sep]
    for lang in CORPUS.keys():
        vals = []
        for m in models:
            d = results[m]["languages"][lang]
            flag = "✅" if d["fits_12_5hz_150wpm"] else "⚠️"
            vals.append(f"{d['tok_per_word']:.2f} ({d['est_tok_s_150wpm']:.1f} {flag})")
        rows.append(f"| `{lang}` | " + " | ".join(vals) + " |")
    rows.append("| **Indic Mean** | " + " | ".join(
        f"**{results[m]['mean_indic_tok_per_word']:.2f}**" for m in models
    ) + " |")
    rows.append("| **Vocab Size** | " + " | ".join(
        f"{results[m]['vocab_size']:,}" for m in models
    ) + " |")
    return "\n".join(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--out", default="eval/phase0_tokenizer_fertility.json")
    args = parser.parse_args()

    # Ensure UTF-8 stdout on Windows consoles
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    results: dict[str, Any] = {}
    for repo_id in args.models:
        print(f"Loading tokenizer: {repo_id} ...", flush=True)
        tok, err = load_tokenizer(repo_id)
        if err is not None or tok is None:
            print(f"  SKIP ({err})", flush=True)
            results[repo_id] = {"error": err}
            continue
        res = evaluate_tokenizer(tok)
        results[repo_id] = res
        print(
            f"  vocab={res['vocab_size']:,}  EN={res['languages']['en']['tok_per_word']:.2f}  "
            f"HI={res['languages']['hi']['tok_per_word']:.2f}  "
            f"Hinglish={res['languages']['hi-en']['tok_per_word']:.2f}  "
            f"IndicMean={res['mean_indic_tok_per_word']:.2f}",
            flush=True,
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + render_markdown(results))
    print(f"\nSaved full JSON to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
