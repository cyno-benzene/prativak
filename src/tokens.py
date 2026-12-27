"""Inner Monologue control tokens and tokenizer helpers for prativak."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

CONTROL_TOKENS: tuple[str, ...] = (
    "<PAD>",
    "<EPAD>",
    "<START_SPEAK>",
    "<BACKCH>",
    "<YIELD>",
    "<LAUGH>",
    "<BREATH>",
)


@dataclass(frozen=True)
class ControlTokenIds:
    pad: int
    epad: int
    start_speak: int
    backch: int
    yield_floor: int
    laugh: int
    breath: int

    def as_dict(self) -> dict[str, int]:
        return {
            "<PAD>": self.pad,
            "<EPAD>": self.epad,
            "<START_SPEAK>": self.start_speak,
            "<BACKCH>": self.backch,
            "<YIELD>": self.yield_floor,
            "<LAUGH>": self.laugh,
            "<BREATH>": self.breath,
        }

    def transition_ids(self) -> set[int]:
        return {self.start_speak, self.backch, self.yield_floor}


def register_control_tokens(tokenizer: Any, tokens: tuple[str, ...] = CONTROL_TOKENS) -> tuple[ControlTokenIds, int]:
    """Add prativak control tokens to a Hugging Face tokenizer (if missing).

    Returns (control_ids, new_vocab_size). Compatible with both transformers
    AutoTokenizer and standalone `tokenizers` (>= 1.0 uses `.compile()`).
    """
    tok = tokenizer
    if hasattr(tok, "add_special_tokens") and hasattr(tok, "get_vocab"):
        # transformers PreTrainedTokenizer / Fast
        existing = set(tok.get_vocab().keys())
        missing = [t for t in tokens if t not in existing]
        if missing:
            tok.add_special_tokens({"additional_special_tokens": missing})
        ids = {t: int(tok.convert_tokens_to_ids(t)) for t in tokens}
        vocab_size = len(tok)
    else:
        # standalone rust `tokenizers` Tokenizer
        if hasattr(tok, "add_special_tokens"):
            tok.add_special_tokens(list(tokens))
        compiled = tok.compile() if hasattr(tok, "compile") else tok
        ids = {t: int(compiled.token_to_id(t)) for t in tokens}
        vocab_size = int(compiled.get_vocab_size())

    ctrl = ControlTokenIds(
        pad=ids["<PAD>"],
        epad=ids["<EPAD>"],
        start_speak=ids["<START_SPEAK>"],
        backch=ids["<BACKCH>"],
        yield_floor=ids["<YIELD>"],
        laugh=ids["<LAUGH>"],
        breath=ids["<BREATH>"],
    )
    return ctrl, vocab_size


def dummy_control_token_ids(base_vocab_size: int = 248320) -> ControlTokenIds:
    """Deterministic control IDs for offline smoke tests without a HF tokenizer."""
    return ControlTokenIds(
        pad=base_vocab_size + 0,
        epad=base_vocab_size + 1,
        start_speak=base_vocab_size + 2,
        backch=base_vocab_size + 3,
        yield_floor=base_vocab_size + 4,
        laugh=base_vocab_size + 5,
        breath=base_vocab_size + 6,
    )
