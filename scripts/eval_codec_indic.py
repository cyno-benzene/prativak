"""Phase 0 Final Gate: Indic Round-Trip Codec Evaluation (Liquid-Codec vs Mimi).

Downloads a small streaming slice from `google/fleurs` (CC-BY-4.0, ungated) across
English and Indic languages, encodes + decodes each clip with:
  1. LiquidAI/Liquid-Codec (`Aalto-Speech-Synthesis/Liquid-Codec-ONNX`, 12.5 Hz, 12 GFSQ)
  2. kyutai/mimi (transformers MimiModel, 12.5 Hz, 8 RVQ)

Measures per language:
  - Log-mel MAE (dB, lower is better)
  - SI-SDR (dB, higher is better)
  - Round-trip Whisper-small WER & CER (and delta vs original clip)
  - Encode/decode latency (ms per 80 ms frame & RTF)

Also saves side-by-side WAVs (`orig`, `liquid`, `mimi`) for listening tests.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr
import torch

SAMPLE_RATE = 24000
ASR_SR = 16000
DEFAULT_LANGS = ["en_us", "hi_in", "bn_in", "ta_in", "mr_in"]
WHISPER_LANG_MAP = {
    "en_us": "english",
    "hi_in": "hindi",
    "bn_in": "bengali",
    "ta_in": "tamil",
    "mr_in": "marathi",
    "te_in": "telugu",
    "gu_in": "gujarati",
    "kn_in": "kannada",
    "ml_in": "malayalam",
    "pa_in": "punjabi",
}


def si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    n = min(len(ref), len(est))
    r = ref[:n].astype(np.float64)
    e = est[:n].astype(np.float64)
    r = r - r.mean()
    e = e - e.mean()
    denom = float(np.dot(r, r)) + 1e-12
    proj = (float(np.dot(e, r)) / denom) * r
    noise = e - proj
    num = float(np.dot(proj, proj)) + 1e-12
    den = float(np.dot(noise, noise)) + 1e-12
    return float(10.0 * np.log10(num / den))


def log_mel_mae_db(ref: np.ndarray, est: np.ndarray, sr: int = SAMPLE_RATE, n_fft: int = 1024, hop: int = 256, n_mels: int = 80) -> float:
    """Pure-PyTorch 80-bin log-mel magnitude MAE (dB) — avoids torchaudio/librosa ABI issues."""
    from src.audio_encoder import build_mel_filterbank

    n = min(len(ref), len(est))
    r = torch.from_numpy(ref[:n].astype(np.float32))
    e = torch.from_numpy(est[:n].astype(np.float32))
    win = torch.hann_window(n_fft)
    fb = build_mel_filterbank(sample_rate=sr, n_fft=n_fft, n_mels=n_mels)

    def _lm(x: torch.Tensor) -> torch.Tensor:
        stft = torch.stft(x, n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
        mag = stft.abs().pow(2)
        mel = torch.matmul(fb, mag).clamp_min(1e-10)
        return 10.0 * torch.log10(mel)

    return float((_lm(r) - _lm(e)).abs().mean().item())


def load_fleurs_clips(lang: str, n_clips: int, max_sec: float = 10.0) -> list[dict[str, Any]]:
    from datasets import Audio, load_dataset

    # Use exact verified parquet path from HF Hub (streaming avoids downloading the full shard)
    url = f"hf://datasets/google/fleurs/parquet-data/{lang}/test-00000-of-00001.parquet"
    ds = load_dataset("parquet", data_files=url, split="train", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    clips: list[dict[str, Any]] = []
    for row in ds:
        audio_info = row["audio"]
        if audio_info.get("bytes"):
            wav, sr = sf.read(io.BytesIO(audio_info["bytes"]), dtype="float32")
        else:
            wav, sr = sf.read(audio_info["path"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SAMPLE_RATE:
            wav = soxr.resample(wav, sr, SAMPLE_RATE)
        max_len = int(max_sec * SAMPLE_RATE)
        if len(wav) > max_len:
            wav = wav[:max_len]
        if len(wav) < SAMPLE_RATE // 2:
            continue
        text = str(row.get("transcription") or row.get("raw_transcription") or "").strip()
        if not text:
            continue
        clips.append({"audio_24k": np.ascontiguousarray(wav, dtype=np.float32), "text": text})
        if len(clips) >= n_clips:
            break
    return clips


class LiquidCodecRunner:
    def __init__(self, fp16_decoder: bool = True, threads: int = 1) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        repo = "Aalto-Speech-Synthesis/Liquid-Codec-ONNX"
        enc_path = hf_hub_download(repo, "encoder.onnx")
        dec_name = "decoder_fp16.onnx" if fp16_decoder else "decoder.onnx"
        dec_path = hf_hub_download(repo, dec_name)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.enc = ort.InferenceSession(enc_path, sess_options=so, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(dec_path, sess_options=so, providers=["CPUExecutionProvider"])

    def round_trip(self, wav_24k: np.ndarray) -> tuple[np.ndarray, float, float]:
        inp = wav_24k[None, :]
        t0 = time.perf_counter()
        codes = self.enc.run(None, {"input_values": inp})[0]
        t1 = time.perf_counter()
        rec = self.dec.run(None, {"audio_codes": codes})[0][0, : len(wav_24k)]
        t2 = time.perf_counter()
        return rec.astype(np.float32), (t1 - t0) * 1000.0, (t2 - t1) * 1000.0


class MimiRunner:
    def __init__(self, device: str = "cpu") -> None:
        from transformers import MimiModel

        self.device = torch.device(device)
        self.model = MimiModel.from_pretrained("kyutai/mimi").to(self.device).eval()

    @torch.no_grad()
    def round_trip(self, wav_24k: np.ndarray) -> tuple[np.ndarray, float, float]:
        x = torch.from_numpy(wav_24k).unsqueeze(0).unsqueeze(0).to(self.device)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        enc = self.model.encode(x, num_quantizers=8)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        rec = self.model.decode(enc.audio_codes).audio_values[0, 0, : len(wav_24k)]
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()
        return rec.float().cpu().numpy(), (t1 - t0) * 1000.0, (t2 - t1) * 1000.0


class WhisperScorer:
    def __init__(self, model_id: str = "openai/whisper-small", device: str | None = None) -> None:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(dev)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).to(self.device).eval()

    @torch.no_grad()
    def transcribe(self, wav_24k: np.ndarray, whisper_lang: str) -> str:
        wav_16k = soxr.resample(wav_24k, SAMPLE_RATE, ASR_SR)
        inputs = self.processor(wav_16k, sampling_rate=ASR_SR, return_tensors="pt")
        feats = inputs.input_features.to(self.device, dtype=self.model.dtype)
        gen_ids = self.model.generate(feats, language=whisper_lang, task="transcribe", max_new_tokens=160)
        return self.processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()


def compute_wer_cer(refs: list[str], hyps: list[str]) -> tuple[float, float]:
    from jiwer import cer, wer

    return round(float(wer(refs, hyps)), 4), round(float(cer(refs, hyps)), 4)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()
    parser.add_argument("--langs", nargs="+", default=DEFAULT_LANGS)
    parser.add_argument("--clips-per-lang", type=int, default=8)
    parser.add_argument("--save-wavs-per-lang", type=int, default=2)
    parser.add_argument("--whisper-model", default="openai/whisper-small")
    parser.add_argument("--skip-whisper", action="store_true")
    parser.add_argument("--mimi-device", default="cpu")
    parser.add_argument("--audio-dir", default="eval_audio")
    parser.add_argument("--out", default="eval/phase0_codec_indic_roundtrip.json")
    args = parser.parse_args()

    print("Loading Liquid-Codec-ONNX (CPU, 1 thread)...", flush=True)
    liquid = LiquidCodecRunner(fp16_decoder=True, threads=1)
    print(f"Loading kyutai/mimi ({args.mimi_device})...", flush=True)
    mimi = MimiRunner(device=args.mimi_device)
    scorer = None if args.skip_whisper else WhisperScorer(args.whisper_model)

    audio_dir = Path(args.audio_dir)
    audio_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {"langs": {}, "config": vars(args)}
    for lang in args.langs:
        print(f"\n=== {lang} ({args.clips_per_lang} clips) ===", flush=True)
        try:
            clips = load_fleurs_clips(lang, args.clips_per_lang)
        except Exception as exc:
            print(f"  SKIP {lang}: {type(exc).__name__}: {exc}", flush=True)
            summary["langs"][lang] = {"error": str(exc)}
            continue
        if not clips:
            print(f"  SKIP {lang}: no clips loaded", flush=True)
            continue

        refs, hyp_orig, hyp_liq, hyp_mimi = [], [], [], []
        liq_mel, mimi_mel, liq_sdr, mimi_sdr = [], [], [], []
        liq_dec_ms, mimi_dec_ms, total_s = 0.0, 0.0, 0.0
        wlang = WHISPER_LANG_MAP.get(lang, "english")

        for idx, c in enumerate(clips):
            wav = c["audio_24k"]
            dur = len(wav) / SAMPLE_RATE
            total_s += dur

            rec_l, _enc_l, dec_l = liquid.round_trip(wav)
            rec_m, _enc_m, dec_m = mimi.round_trip(wav)
            liq_dec_ms += dec_l
            mimi_dec_ms += dec_m

            liq_mel.append(log_mel_mae_db(wav, rec_l))
            mimi_mel.append(log_mel_mae_db(wav, rec_m))
            liq_sdr.append(si_sdr(wav, rec_l))
            mimi_sdr.append(si_sdr(wav, rec_m))

            if idx < args.save_wavs_per_lang:
                sf.write(audio_dir / f"{lang}_{idx}_orig.wav", wav, SAMPLE_RATE)
                sf.write(audio_dir / f"{lang}_{idx}_liquid.wav", rec_l, SAMPLE_RATE)
                sf.write(audio_dir / f"{lang}_{idx}_mimi.wav", rec_m, SAMPLE_RATE)

            if scorer is not None:
                refs.append(c["text"])
                hyp_orig.append(scorer.transcribe(wav, wlang))
                hyp_liq.append(scorer.transcribe(rec_l, wlang))
                hyp_mimi.append(scorer.transcribe(rec_m, wlang))

        entry: dict[str, Any] = {
            "n_clips": len(clips),
            "total_audio_s": round(total_s, 2),
            "liquid_log_mel_mae_db": round(float(np.mean(liq_mel)), 3),
            "mimi_log_mel_mae_db": round(float(np.mean(mimi_mel)), 3),
            "liquid_si_sdr_db": round(float(np.mean(liq_sdr)), 2),
            "mimi_si_sdr_db": round(float(np.mean(mimi_sdr)), 2),
            "liquid_dec_rtf": round((liq_dec_ms / 1000.0) / max(total_s, 1e-6), 4),
            "mimi_dec_rtf": round((mimi_dec_ms / 1000.0) / max(total_s, 1e-6), 4),
        }
        if scorer is not None:
            o_wer, o_cer = compute_wer_cer(refs, hyp_orig)
            l_wer, l_cer = compute_wer_cer(refs, hyp_liq)
            m_wer, m_cer = compute_wer_cer(refs, hyp_mimi)
            entry.update({
                "orig_wer": o_wer, "orig_cer": o_cer,
                "liquid_wer": l_wer, "liquid_cer": l_cer,
                "liquid_delta_wer": round(l_wer - o_wer, 4),
                "mimi_wer": m_wer, "mimi_cer": m_cer,
                "mimi_delta_wer": round(m_wer - o_wer, 4),
            })
        summary["langs"][lang] = entry
        print(" ", json.dumps(entry), flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n| Lang | Mel MAE (L / M) dB ↓ | SI-SDR (L / M) dB ↑ | ΔWER (L / M) ↓ | Dec RTF (L / M) ↓ |")
    print("| :--- | ---: | ---: | ---: | ---: |")
    for lang, e in summary["langs"].items():
        if "error" in e:
            print(f"| `{lang}` | error | error | error | error |")
            continue
        dw = f"{e['liquid_delta_wer']:+.3f} / {e['mimi_delta_wer']:+.3f}" if "liquid_delta_wer" in e else "—"
        print(
            f"| `{lang}` | {e['liquid_log_mel_mae_db']:.2f} / {e['mimi_log_mel_mae_db']:.2f} "
            f"| {e['liquid_si_sdr_db']:.1f} / {e['mimi_si_sdr_db']:.1f} "
            f"| {dw} | {e['liquid_dec_rtf']:.4f} / {e['mimi_dec_rtf']:.4f} |"
        )
    print(f"\nSaved JSON to {out_path} and WAVs to {audio_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
