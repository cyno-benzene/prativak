"""Synthetic Dual-Track Full-Duplex Hinglish / Hindi / EN Generator (`prativak`).

Assembles two parallel audio tracks (`user` @ 16 kHz, `agent` @ 24 kHz) on an exact
12.5 Hz (80 ms) tick grid from structured multi-turn scripts supporting:
  - natural turn gaps & hesitations
  - backchannels (`<BACKCH>`: "haan ji", "achha", "hmm", "okay")
  - barge-in interrupts (`<YIELD>`: agent stops within 1-2 ticks when user cuts in!)
  - optional delayed echo bleed (-20 dB to -10 dB) leaked from agent -> user (Stage 4!)

Supports pluggable TTS:
  - `--tts dummy`    : deterministic sine-burst speech envelopes for offline pipeline testing
  - `--tts wav-dir`  : load pre-rendered WAV clips referenced by `"wav"` field in JSONL scripts
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from scripts.shards.common import (
    FPS,
    NUM_CODEBOOKS,
    SAMPLES_PER_TICK_16K,
    SAMPLES_PER_TICK_24K,
    SR_AGENT,
    SR_USER,
    LiquidCodecEncoder,
    WebDatasetShardWriter,
    compute_energy_vad,
    compute_transition_mask,
    distribute_words_to_ticks,
    encode_user_audio,
    resample_audio,
    upload_shards_to_hf,
)

# Starter Hindi / Hinglish / Indian-English conversational scripts demonstrating duplex events
STARTER_DIALOGUES: list[dict[str, Any]] = [
    {
        "id": "hinglish_upi_001",
        "lang": "hi-en",
        "turns": [
            {"role": "user", "text": "Haan bhai ek minute, mera UPI payment pending dikha raha hai subah se.", "gap_ms": 0},
            {"role": "agent", "text": "Achha", "event": "backchannel", "overlap_ms": 240},
            {"role": "agent", "text": "Haan samajh gaya, aap transaction ID check karke bank app mein dispute raise kar sakte ho.", "gap_ms": 240},
            {"role": "user", "text": "Ruko ruko, paise cut gaye hain par receipt nahi aayi.", "event": "interrupt", "overlap_ms": 320},
            {"role": "agent", "text": "Okay got it, usually T plus 1 working day mein auto refund ho jaata hai.", "gap_ms": 160},
        ],
    },
    {
        "id": "hi_train_002",
        "lang": "hi",
        "turns": [
            {"role": "user", "text": "अरे कल सुबह की ट्रेन कितने बजे की है थोड़ा बता सकते हो?", "gap_ms": 0},
            {"role": "agent", "text": "जी बिल्कुल, ट्रेन सुबह साढ़े छह बजे प्लेटफॉर्म नंबर चार से छूटेगी।", "gap_ms": 320},
            {"role": "user", "text": "अच्छा ठीक है, थैंक यू भाई।", "gap_ms": 400},
            {"role": "agent", "text": "कोई बात नहीं, सुरक्षित यात्रा!", "gap_ms": 160},
        ],
    },
    {
        "id": "en_in_meeting_003",
        "lang": "en-IN",
        "turns": [
            {"role": "user", "text": "Actually I will be reaching the office in fifteen minutes only, can we push the call?", "gap_ms": 0},
            {"role": "agent", "text": "hmm", "event": "backchannel", "overlap_ms": 160},
            {"role": "agent", "text": "Sure, I have moved the standup to four thirty and updated the invite.", "gap_ms": 240},
        ],
    },
]


def _dummy_tts(text: str, sr: int, rng: random.Random, is_agent: bool = False) -> np.ndarray:
    """Deterministic speech-like modulated tone matching approximate word duration."""
    n_words = max(1, len(text.split()))
    dur_s = max(0.32, n_words * rng.uniform(0.32, 0.45))
    n = int(round(dur_s * sr))
    t = np.arange(n, dtype=np.float32) / sr
    f0 = rng.uniform(165.0, 210.0) if is_agent else rng.uniform(110.0, 260.0)
    # Amplitude-modulated syllable envelope
    env = 0.5 * (1.0 + np.sin(2 * np.pi * (n_words / dur_s) * t))
    wav = 0.18 * env * np.sin(2 * np.pi * f0 * t)
    return wav.astype(np.float32)


def add_echo_bleed(user_24k: np.ndarray, agent_24k: np.ndarray, rng: random.Random, min_db: float = -22.0, max_db: float = -12.0) -> np.ndarray:
    """Leak a slightly delayed, attenuated copy of agent speaker output into user mic."""
    delay_samples = int(rng.uniform(0.02, 0.10) * SR_AGENT)
    gain = 10.0 ** (rng.uniform(min_db, max_db) / 20.0)
    out = user_24k.copy()
    if delay_samples < len(out):
        n = min(len(agent_24k), len(out) - delay_samples)
        out[delay_samples : delay_samples + n] += gain * agent_24k[:n]
    return np.clip(out, -1.0, 1.0)


def render_dialogue(
    dlg: dict[str, Any],
    tts_mode: str,
    rng: random.Random,
    wav_dir: Path | None = None,
    echo_prob: float = 0.35,
    tokenizer: Any | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    """Assemble dual-track audio + exact Inner Monologue control token alignment."""
    placed: list[tuple[int, int, str, str, np.ndarray, str]] = []  # (start_t, end_t, role, text, wav_24k, event)
    cursor_tick = 2
    prev_agent_end = 0

    for turn in dlg["turns"]:
        role = turn["role"]
        text = turn["text"]
        event = turn.get("event", "")

        if tts_mode == "wav-dir" and wav_dir is not None and turn.get("wav"):
            w, sr = sf.read(wav_dir / turn["wav"], dtype="float32")
            wav_24k = resample_audio(w, int(sr), SR_AGENT)
        else:
            wav_24k = _dummy_tts(text, SR_AGENT, rng, is_agent=(role == "agent"))

        dur_ticks = max(1, int(np.ceil(len(wav_24k) / SAMPLES_PER_TICK_24K)))
        overlap_ticks = int(round(turn.get("overlap_ms", 0) / 80.0))
        gap_ticks = int(round(turn.get("gap_ms", 240) / 80.0))

        if event == "backchannel":
            start_t = max(2, cursor_tick - max(2, overlap_ticks))
        elif event == "interrupt":
            # User barges in during the previous agent turn!
            start_t = max(2, prev_agent_end - max(2, overlap_ticks))
        else:
            start_t = max(0, cursor_tick + gap_ticks)

        end_t = start_t + dur_ticks
        placed.append((start_t, end_t, role, text, wav_24k, event))
        if role == "agent" and event != "backchannel":
            prev_agent_end = end_t
        if event != "backchannel":
            cursor_tick = max(cursor_tick, end_t)

    total_ticks = max(e for _, e, *_ in placed) + 4
    user_24k = np.zeros(total_ticks * SAMPLES_PER_TICK_24K, dtype=np.float32)
    agent_24k = np.zeros(total_ticks * SAMPLES_PER_TICK_24K, dtype=np.float32)
    text_ticks = ["<PAD>"] * total_ticks
    yield_ticks: list[int] = []

    for start_t, end_t, role, text, wav_24k, event in placed:
        s0 = start_t * SAMPLES_PER_TICK_24K
        seg = wav_24k[: (total_ticks * SAMPLES_PER_TICK_24K - s0)]
        if role == "user":
            user_24k[s0 : s0 + len(seg)] += seg
            if event == "interrupt":
                # Agent yields immediately (1 tick after barge-in onset)
                yt = min(total_ticks - 1, start_t + 1)
                text_ticks[yt] = "<YIELD>"
                yield_ticks.append(yt)
        else:
            agent_24k[s0 : s0 + len(seg)] += seg
            if event == "backchannel":
                text_ticks[max(0, start_t - 1)] = "<BACKCH>"
            else:
                local_vad = [1] * (end_t - start_t)
                aligned = distribute_words_to_ticks(text, local_vad, tokenizer=tokenizer, lookahead_ticks=1)
                for offset, tok in enumerate(aligned):
                    idx = start_t - 1 + offset
                    if 0 <= idx < total_ticks and text_ticks[idx] == "<PAD>":
                        text_ticks[idx] = tok

    # Simulate real laptop speaker echo bleed for Stage 4 robustness
    if rng.random() < echo_prob:
        user_24k = add_echo_bleed(user_24k, agent_24k, rng)

    user_16k = resample_audio(np.clip(user_24k, -1.0, 1.0), SR_AGENT, SR_USER)
    return user_16k, np.clip(agent_24k, -1.0, 1.0), text_ticks, yield_ticks


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()
    parser.add_argument("--scripts-jsonl", help="Optional JSONL of dialogues (default: built-in starter bank)")
    parser.add_argument("--tts", choices=["dummy", "wav-dir"], default="dummy")
    parser.add_argument("--wav-dir", help="Root folder containing pre-rendered turn WAVs (for --tts wav-dir)")
    parser.add_argument("--echo-prob", type=float, default=0.35)
    parser.add_argument("--skip-codec", action="store_true", help="Write zero codes (offline dry run)")
    parser.add_argument("--out-dir", default="shards/v0.1/synth-duplex")
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--hf-repo", default="lokit2356/prativak-shards")
    parser.add_argument("--hf-path", default="v0.1/stage3-synth-duplex")
    args = parser.parse_args()

    if args.scripts_jsonl:
        dialogues = [json.loads(line) for line in Path(args.scripts_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        dialogues = STARTER_DIALOGUES

    rng = random.Random(args.seed)
    codec = None if args.skip_codec else LiquidCodecEncoder(cuda=not args.no_cuda)
    wav_dir = Path(args.wav_dir) if args.wav_dir else None
    out_dir = Path(args.out_dir)
    writer = WebDatasetShardWriter(out_dir, prefix="shard", samples_per_shard=400)

    for dlg in dialogues:
        u16, a24, text_ticks, yield_ticks = render_dialogue(dlg, args.tts, rng, wav_dir=wav_dir, echo_prob=args.echo_prob)
        num_ticks = len(text_ticks)
        u_vad = compute_energy_vad(u16, SR_USER, num_ticks)
        a_vad = compute_energy_vad(a24, SR_AGENT, num_ticks)
        trans = compute_transition_mask(a_vad, u_vad, text_ticks)
        u_bytes, u_ext = encode_user_audio(u16)
        codes = (
            np.zeros((num_ticks, NUM_CODEBOOKS), dtype=np.int16)
            if codec is None
            else codec.encode_24k(a24, num_ticks)
        )
        meta = {
            "id": dlg["id"],
            "lang": dlg.get("lang", "hi-en"),
            "source": f"synth_duplex_{args.tts}",
            "fps": FPS,
            "num_ticks": num_ticks,
            "user_transcript": " ".join(t["text"] for t in dlg["turns"] if t["role"] == "user"),
            "agent_text_ticks": text_ticks,
            "user_vad_mask": u_vad,
            "agent_vad_mask": a_vad,
            "transition_mask": trans,
            "yield_ticks": yield_ticks,
            "stage_tags": ["stage3-duplex", "synth"],
        }
        writer.write_sample(dlg["id"], u_bytes, u_ext, codes, meta)

    shards = writer.close()
    manifest = {"num_dialogues": len(dialogues), "num_shards": len(shards), "tts": args.tts, "skip_codec": args.skip_codec}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(shards)} shard(s), {len(dialogues)} synthetic duplex dialogues -> {out_dir}")

    if args.push:
        upload_shards_to_hf(out_dir, repo_id=args.hf_repo, path_in_repo=args.hf_path)
        print("Upload complete!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
