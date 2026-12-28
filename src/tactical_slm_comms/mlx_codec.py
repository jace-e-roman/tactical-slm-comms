"""Native Apple Silicon mlx_lm semantic codec (supports optional LoRA adapters and RX LLM reconstruction)."""

from __future__ import annotations

import json
import time

from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

from .compressor import (
    CompressionResult,
    _EXTRACTION_SYSTEM_PROMPT,
    _RECONSTRUCT_SYSTEM_PROMPT,
    _parse_json_object,
    _regex_fallback_frame,
)
from .schema import TacticalFrame, encode_frame, decode_frame


class MLXSemanticCodec:
    """Edge tactical semantic codec running natively on Apple Silicon via mlx_lm."""

    def __init__(
        self,
        model_id: str = "mlx-community/Llama-3.2-3B-Instruct-4bit",
        adapter_path: str | None = None,
        reconstruct_with_llm: bool = False,
    ) -> None:
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.reconstruct_with_llm = reconstruct_with_llm
        tag = model_id.split("/")[-1]
        self.name = f"mlx-slm:{tag}" + ("+lora" if adapter_path else "")
        self.model, self.tokenizer = load(model_id, adapter_path=adapter_path)
        self._sampler = make_sampler(temp=0.0)

    def _chat(self, system_prompt: str, user_prompt: str, max_tokens: int = 140) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=self._sampler,
            verbose=False,
        )

    def run(self, text: str) -> CompressionResult:
        raw = text.encode("utf-8")
        t0 = time.perf_counter()
        used_fallback = False
        err_msg: str | None = None
        try:
            reply = self._chat(_EXTRACTION_SYSTEM_PROMPT, text, max_tokens=150)
            parsed = _parse_json_object(reply)
            frame = TacticalFrame.from_dict(parsed)
        except Exception as exc:
            used_fallback = True
            err_msg = str(exc)
            frame = _regex_fallback_frame(text)

        packet = encode_frame(frame)
        t1 = time.perf_counter()

        dec_frame = decode_frame(packet)
        if self.reconstruct_with_llm:
            try:
                brief = self._chat(
                    _RECONSTRUCT_SYSTEM_PROMPT,
                    json.dumps(dec_frame.to_dict()),
                    max_tokens=110,
                ).strip()
            except Exception:
                brief = ""
            if not brief:
                brief = (
                    f"[{dec_frame.priority.name} {dec_frame.msg_type.name}] "
                    f"Unit {dec_frame.unit_id} at {dec_frame.grid} "
                    f"(threat={dec_frame.threat_level}, count={dec_frame.entity_count}): "
                    f"{dec_frame.summary_code}"
                )
        else:
            brief = (
                f"[{dec_frame.priority.name} {dec_frame.msg_type.name}] "
                f"Unit {dec_frame.unit_id} at {dec_frame.grid} "
                f"(threat={dec_frame.threat_level}, count={dec_frame.entity_count}): "
                f"{dec_frame.summary_code}"
            )
        t2 = time.perf_counter()

        ratio = len(raw) / len(packet) if packet else 0.0
        return CompressionResult(
            codec_name=self.name,
            raw_bytes=len(raw),
            compressed_bytes=len(packet),
            compression_ratio=round(ratio, 3),
            payload=packet,
            reconstructed_text=brief,
            encode_latency_ms=round((t1 - t0) * 1000.0, 2),
            decode_latency_ms=round((t2 - t1) * 1000.0, 2),
            frame=dec_frame,
            used_fallback=used_fallback,
            error=err_msg,
        )
