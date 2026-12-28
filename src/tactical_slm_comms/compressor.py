"""Baseline and SLM-based semantic compressors for low-bandwidth tactical links."""

from __future__ import annotations

import json
import lzma
import re
import time
import zlib
from dataclasses import dataclass

import requests

from .schema import TacticalFrame, MsgType, Priority, encode_frame, decode_frame


@dataclass
class CompressionResult:
    codec_name: str
    raw_bytes: int
    compressed_bytes: int
    compression_ratio: float
    payload: bytes
    reconstructed_text: str
    encode_latency_ms: float
    decode_latency_ms: float
    frame: TacticalFrame | None = None
    used_fallback: bool = False
    error: str | None = None


class RawCodec:
    name = "raw-utf8"

    def run(self, text: str) -> CompressionResult:
        t0 = time.perf_counter()
        raw = text.encode("utf-8")
        t1 = time.perf_counter()
        decoded = raw.decode("utf-8", errors="replace")
        t2 = time.perf_counter()
        return CompressionResult(
            codec_name=self.name,
            raw_bytes=len(raw),
            compressed_bytes=len(raw),
            compression_ratio=1.0,
            payload=raw,
            reconstructed_text=decoded,
            encode_latency_ms=round((t1 - t0) * 1000.0, 3),
            decode_latency_ms=round((t2 - t1) * 1000.0, 3),
        )


class ZlibCodec:
    name = "zlib-9"

    def run(self, text: str) -> CompressionResult:
        raw = text.encode("utf-8")
        t0 = time.perf_counter()
        comp = zlib.compress(raw, level=9)
        t1 = time.perf_counter()
        decoded = zlib.decompress(comp).decode("utf-8", errors="replace")
        t2 = time.perf_counter()
        ratio = len(raw) / len(comp) if comp else 0.0
        return CompressionResult(
            codec_name=self.name,
            raw_bytes=len(raw),
            compressed_bytes=len(comp),
            compression_ratio=round(ratio, 3),
            payload=comp,
            reconstructed_text=decoded,
            encode_latency_ms=round((t1 - t0) * 1000.0, 3),
            decode_latency_ms=round((t2 - t1) * 1000.0, 3),
        )


class LzmaCodec:
    name = "lzma"

    def run(self, text: str) -> CompressionResult:
        raw = text.encode("utf-8")
        t0 = time.perf_counter()
        comp = lzma.compress(raw)
        t1 = time.perf_counter()
        decoded = lzma.decompress(comp).decode("utf-8", errors="replace")
        t2 = time.perf_counter()
        ratio = len(raw) / len(comp) if comp else 0.0
        return CompressionResult(
            codec_name=self.name,
            raw_bytes=len(raw),
            compressed_bytes=len(comp),
            compression_ratio=round(ratio, 3),
            payload=comp,
            reconstructed_text=decoded,
            encode_latency_ms=round((t1 - t0) * 1000.0, 3),
            decode_latency_ms=round((t2 - t1) * 1000.0, 3),
        )


_EXTRACTION_SYSTEM_PROMPT = """You are a tactical edge communications encoder.
Extract the message into a single compact JSON object with these exact keys:
- "msg_type": one of ["SITREP","SALUTE","ISR_CONTACT","MEDEVAC","LOGISTICS","EW_ALERT","COMMAND"]
- "priority": one of ["ROUTINE","PRIORITY","IMMEDIATE","FLASH"]
- "unit_id": short unit/callsign string (e.g. "ALPHA-2")
- "grid": MGRS grid or coordinates string (e.g. "38SMB44812903")
- "threat_level": integer 0..3 (0=none, 1=low, 2=moderate, 3=critical)
- "entity_count": integer count of primary entities/vehicles/casualties/items
- "summary_code": ultra-compact telegraphic summary <= 55 chars preserving key tactical facts and requests

Output ONLY valid JSON. No markdown, no explanation."""

_RECONSTRUCT_SYSTEM_PROMPT = """You are a tactical edge communications decoder.
Given a compact structured tactical frame, expand it into a clear, concise 1-2 sentence military brief preserving every callsign, grid, count, threat, and requested action."""


def _parse_json_object(text: str) -> dict:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def _regex_fallback_frame(text: str) -> TacticalFrame:
    upper = text.upper()
    msg_type = MsgType.SITREP
    for kw, mt in [
        ("MEDEVAC", MsgType.MEDEVAC),
        ("CASUALT", MsgType.MEDEVAC),
        ("SALUTE", MsgType.SALUTE),
        ("JAMMING", MsgType.EW_ALERT),
        ("EW ", MsgType.EW_ALERT),
        ("RESUPPLY", MsgType.LOGISTICS),
        ("AMMO", MsgType.LOGISTICS),
        ("ISR", MsgType.ISR_CONTACT),
        ("CONTACT", MsgType.ISR_CONTACT),
        ("ORDER", MsgType.COMMAND),
    ]:
        if kw in upper:
            msg_type = mt
            break

    priority = Priority.ROUTINE
    if "FLASH" in upper or "CRITICAL" in upper or "URGENT" in upper:
        priority = Priority.FLASH
    elif "IMMEDIATE" in upper:
        priority = Priority.IMMEDIATE
    elif "PRIORITY" in upper:
        priority = Priority.PRIORITY

    grid_match = re.search(r"\b\d{1,2}[A-Z]{3}\d{4,10}\b", upper)
    grid = grid_match.group(0) if grid_match else "UNK"

    unit_match = re.search(r"\b([A-Z]+-\d+)\b", upper)
    unit_id = unit_match.group(1) if unit_match else "UNK"

    count_match = re.search(r"\b(\d+)\s*(?:x|vehicles|tanks|personnel|casualties|drones|uavs|pallets)\b", text, re.I)
    entity_count = int(count_match.group(1)) if count_match else 0

    threat_level = 3 if priority == Priority.FLASH else (2 if priority == Priority.IMMEDIATE else 1)
    summary_code = re.sub(r"\s+", " ", text).strip()[:55]

    return TacticalFrame(
        msg_type=msg_type,
        priority=priority,
        unit_id=unit_id,
        grid=grid,
        threat_level=threat_level,
        entity_count=entity_count,
        summary_code=summary_code,
    )


class RegexCodec:
    """Rule-based regex extractor baseline (no LLM) packed into TacticalFrame binary."""

    name = "regex-baseline"

    def run(self, text: str) -> CompressionResult:
        raw = text.encode("utf-8")
        t0 = time.perf_counter()
        frame = _regex_fallback_frame(text)
        packet = encode_frame(frame)
        t1 = time.perf_counter()
        dec_frame = decode_frame(packet)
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
            encode_latency_ms=round((t1 - t0) * 1000.0, 3),
            decode_latency_ms=round((t2 - t1) * 1000.0, 3),
            frame=dec_frame,
            used_fallback=False,
        )


class OllamaSemanticCodec:
    """Uses a local Ollama SLM to encode tactical prose into a binary TacticalFrame and reconstruct on RX."""

    def __init__(
        self,
        model: str = "qwen3:1.7b",
        base_url: str = "http://127.0.0.1:11434",
        reconstruct_with_llm: bool = False,
        timeout_s: float = 45.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.reconstruct_with_llm = reconstruct_with_llm
        self.timeout_s = timeout_s
        self.name = f"slm:{model}"

    def _chat(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
        payload: dict = {
            "model": self.model,
            "stream": False,
            "think": False,
            "options": {"temperature": 0.0, "num_predict": 180},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if json_mode:
            payload["format"] = "json"
        resp = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("message", {}).get("content", "")

    def encode(self, text: str) -> tuple[bytes, TacticalFrame, bool, str | None]:
        used_fallback = False
        err_msg: str | None = None
        try:
            raw_reply = self._chat(_EXTRACTION_SYSTEM_PROMPT, text, json_mode=True)
            parsed = _parse_json_object(raw_reply)
            frame = TacticalFrame.from_dict(parsed)
        except Exception as exc:
            used_fallback = True
            err_msg = str(exc)
            frame = _regex_fallback_frame(text)
        packet = encode_frame(frame)
        return packet, frame, used_fallback, err_msg

    def decode(self, packet: bytes) -> tuple[TacticalFrame, str]:
        frame = decode_frame(packet)
        if self.reconstruct_with_llm:
            try:
                brief = self._chat(
                    _RECONSTRUCT_SYSTEM_PROMPT,
                    json.dumps(frame.to_dict()),
                    json_mode=False,
                ).strip()
                if brief:
                    return frame, brief
            except Exception:
                pass

        brief = (
            f"[{frame.priority.name} {frame.msg_type.name}] "
            f"Unit {frame.unit_id} at {frame.grid} "
            f"(threat={frame.threat_level}, count={frame.entity_count}): "
            f"{frame.summary_code}"
        )
        return frame, brief

    def run(self, text: str) -> CompressionResult:
        raw = text.encode("utf-8")
        t0 = time.perf_counter()
        packet, frame, used_fallback, err_msg = self.encode(text)
        t1 = time.perf_counter()
        dec_frame, brief = self.decode(packet)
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
