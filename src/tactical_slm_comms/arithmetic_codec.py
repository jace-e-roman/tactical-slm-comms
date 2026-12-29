"""Lossless LLM-driven 32-bit integer arithmetic coding using local mlx_lm."""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass

import numpy as np

from .compressor import CompressionResult


_PRECISION = 32
_FULL = 1 << _PRECISION
_HALF = 1 << (_PRECISION - 1)
_QUARTER = 1 << (_PRECISION - 2)
_THREE_QUARTERS = 3 * _QUARTER
_TOT_FREQ = 1 << 20  # 1,048,576


class _BitWriter:
    def __init__(self) -> None:
        self.buf = bytearray()
        self.curr = 0
        self.nbits = 0

    def write_bit(self, bit: int) -> None:
        self.curr = (self.curr << 1) | (bit & 1)
        self.nbits += 1
        if self.nbits == 8:
            self.buf.append(self.curr)
            self.curr = 0
            self.nbits = 0

    def finish(self) -> bytes:
        if self.nbits > 0:
            self.buf.append(self.curr << (8 - self.nbits))
        return bytes(self.buf)


class _BitReader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.byte_idx = 0
        self.bit_idx = 0

    def read_bit(self) -> int:
        if self.byte_idx >= len(self.data):
            return 0
        bit = (self.data[self.byte_idx] >> (7 - self.bit_idx)) & 1
        self.bit_idx += 1
        if self.bit_idx == 8:
            self.bit_idx = 0
            self.byte_idx += 1
        return bit


def _logits_to_freqs(logits_1d: np.ndarray, vocab_size: int) -> np.ndarray:
    """Convert 1D float32 logits into strictly positive integer frequencies summing to _TOT_FREQ."""
    x = logits_1d[:vocab_size].astype(np.float64)
    x -= np.max(x)
    probs = np.exp(x)
    probs /= np.sum(probs)

    # Reserve 1 count per token so every symbol is encodable, distribute remainder proportionally.
    budget = _TOT_FREQ - vocab_size
    freqs = np.ones(vocab_size, dtype=np.int64) + np.floor(probs * budget).astype(np.int64)
    diff = _TOT_FREQ - int(np.sum(freqs))
    if diff > 0:
        top_idx = int(np.argmax(probs))
        freqs[top_idx] += diff
    elif diff < 0:
        # Rare rounding edge case
        for idx in np.argsort(-freqs):
            take = min(-diff, int(freqs[idx]) - 1)
            freqs[idx] -= take
            diff += take
            if diff == 0:
                break
    return freqs


def arithmetic_encode_tokens(
    tokens: list[int],
    logits_provider,
    vocab_size: int,
) -> bytes:
    """Encode token IDs losslessly using a 32-bit arithmetic coder."""
    low = 0
    high = _FULL - 1
    pending = 0
    bw = _BitWriter()

    def _emit(bit: int) -> None:
        nonlocal pending
        bw.write_bit(bit)
        while pending > 0:
            bw.write_bit(bit ^ 1)
            pending -= 1

    for tok in tokens:
        logits = logits_provider(tok, step_only=False)
        freqs = _logits_to_freqs(logits, vocab_size)
        cum = np.zeros(vocab_size + 1, dtype=np.int64)
        np.cumsum(freqs, out=cum[1:])

        c_low = int(cum[tok])
        c_high = int(cum[tok + 1])

        rng = high - low + 1
        high = low + (rng * c_high) // _TOT_FREQ - 1
        low = low + (rng * c_low) // _TOT_FREQ

        while True:
            if high < _HALF:
                _emit(0)
            elif low >= _HALF:
                _emit(1)
                low -= _HALF
                high -= _HALF
            elif low >= _QUARTER and high < _THREE_QUARTERS:
                pending += 1
                low -= _QUARTER
                high -= _QUARTER
            else:
                break
            low = (low << 1) & (_FULL - 1)
            high = ((high << 1) | 1) & (_FULL - 1)

        logits_provider(tok, step_only=True)

    pending += 1
    if low < _QUARTER:
        _emit(0)
    else:
        _emit(1)

    return struct.pack(">H", len(tokens)) + bw.finish()


def arithmetic_decode_tokens(
    payload: bytes,
    logits_provider,
    vocab_size: int,
) -> list[int]:
    """Decode token IDs losslessly from an arithmetic-coded payload."""
    num_tokens = struct.unpack(">H", payload[:2])[0]
    br = _BitReader(payload[2:])

    value = 0
    for _ in range(_PRECISION):
        value = (value << 1) | br.read_bit()

    low = 0
    high = _FULL - 1
    out: list[int] = []

    for _ in range(num_tokens):
        logits = logits_provider(0, step_only=False)
        freqs = _logits_to_freqs(logits, vocab_size)
        cum = np.zeros(vocab_size + 1, dtype=np.int64)
        np.cumsum(freqs, out=cum[1:])

        rng = high - low + 1
        scaled = ((value - low + 1) * _TOT_FREQ - 1) // rng
        tok = int(np.searchsorted(cum, scaled, side="right") - 1)
        tok = max(0, min(vocab_size - 1, tok))
        out.append(tok)

        c_low = int(cum[tok])
        c_high = int(cum[tok + 1])
        high = low + (rng * c_high) // _TOT_FREQ - 1
        low = low + (rng * c_low) // _TOT_FREQ

        while True:
            if high < _HALF:
                pass
            elif low >= _HALF:
                value -= _HALF
                low -= _HALF
                high -= _HALF
            elif low >= _QUARTER and high < _THREE_QUARTERS:
                value -= _QUARTER
                low -= _QUARTER
                high -= _QUARTER
            else:
                break
            low = (low << 1) & (_FULL - 1)
            high = ((high << 1) | 1) & (_FULL - 1)
            value = ((value << 1) | br.read_bit()) & (_FULL - 1)

        logits_provider(tok, step_only=True)

    return out


class MLXArithmeticCodec:
    """Lossless LLM entropy coder backed by local mlx_lm."""

    def __init__(
        self,
        model_id: str = "mlx-community/Llama-3.2-3B-Instruct-4bit",
        shared_prefix: str = "Tactical military report:\n",
    ) -> None:
        self.model_id = model_id
        self.shared_prefix = shared_prefix
        self.name = f"mlx-arith:{model_id.split('/')[-1]}"
        # MLX only runs on Apple silicon, so it is imported when a model is needed.
        from mlx_lm import load

        self.model, self.tokenizer = load(model_id)
        self.prefix_tokens = self.tokenizer.encode(shared_prefix, add_special_tokens=True)
        self.vocab_size = self.tokenizer.vocab_size

    def _make_stepper(self):
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        cache = make_prompt_cache(self.model)
        x = mx.array([self.prefix_tokens])
        out = self.model(x, cache=cache)
        mx.eval(out)
        next_logits = np.array(out[0, -1, :], dtype=np.float32)

        def _provider(tok: int, step_only: bool) -> np.ndarray:
            nonlocal next_logits
            if not step_only:
                return next_logits
            nxt = mx.array([[tok]])
            step_out = self.model(nxt, cache=cache)
            mx.eval(step_out)
            next_logits = np.array(step_out[0, -1, :], dtype=np.float32)
            return next_logits

        return _provider

    def run(self, text: str, verify_decode: bool = True) -> CompressionResult:
        raw = text.encode("utf-8")
        tokens = self.tokenizer.encode(text, add_special_tokens=False)

        t0 = time.perf_counter()
        enc_provider = self._make_stepper()
        payload = arithmetic_encode_tokens(tokens, enc_provider, self.vocab_size)
        t1 = time.perf_counter()

        if verify_decode:
            dec_provider = self._make_stepper()
            dec_tokens = arithmetic_decode_tokens(payload, dec_provider, self.vocab_size)
            reconstructed = self.tokenizer.decode(dec_tokens)
        else:
            reconstructed = text
        t2 = time.perf_counter()

        ratio = len(raw) / len(payload) if payload else 0.0
        return CompressionResult(
            codec_name=self.name,
            raw_bytes=len(raw),
            compressed_bytes=len(payload),
            compression_ratio=round(ratio, 3),
            payload=payload,
            reconstructed_text=reconstructed,
            encode_latency_ms=round((t1 - t0) * 1000.0, 2),
            decode_latency_ms=round((t2 - t1) * 1000.0, 2),
        )
