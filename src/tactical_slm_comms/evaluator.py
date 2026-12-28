"""Evaluation metrics for low-bandwidth tactical semantic compression."""

from __future__ import annotations

from dataclasses import dataclass

from .channel import DDILChannel
from .compressor import CompressionResult
from .dataset import TacticalSample


@dataclass
class SampleEval:
    sample_id: str
    codec_name: str
    raw_bytes: int
    compressed_bytes: int
    compression_ratio: float
    wire_bytes_1200bps: int
    air_time_1200bps_ms: float
    encode_latency_ms: float
    decode_latency_ms: float
    keyword_recall: float
    field_accuracy: float | None
    used_fallback: bool


@dataclass
class BenchmarkSummary:
    codec_name: str
    num_samples: int
    avg_raw_bytes: float
    avg_compressed_bytes: float
    avg_compression_ratio: float
    avg_air_time_1200bps_ms: float
    avg_encode_latency_ms: float
    avg_decode_latency_ms: float
    avg_keyword_recall: float
    avg_field_accuracy: float | None
    fallback_rate: float


def evaluate_fidelity(sample: TacticalSample, result: CompressionResult, channel: DDILChannel) -> SampleEval:
    tx = channel.transmit(result.payload, seed=42)
    recon_upper = result.reconstructed_text.upper()

    hits = sum(1 for term in sample.key_terms if term.upper() in recon_upper)
    keyword_recall = hits / len(sample.key_terms) if sample.key_terms else 1.0

    field_accuracy: float | None = None
    if result.frame is not None:
        checks = [
            result.frame.msg_type.name == sample.expected_msg_type,
            result.frame.priority.name == sample.expected_priority,
            result.frame.unit_id.upper() == sample.expected_unit_id.upper(),
            result.frame.grid.upper() == sample.expected_grid.upper(),
            result.frame.entity_count == sample.expected_entity_count,
        ]
        field_accuracy = round(sum(1 for c in checks if c) / len(checks), 3)

    return SampleEval(
        sample_id=sample.sample_id,
        codec_name=result.codec_name,
        raw_bytes=result.raw_bytes,
        compressed_bytes=result.compressed_bytes,
        compression_ratio=result.compression_ratio,
        wire_bytes_1200bps=tx.wire_bytes,
        air_time_1200bps_ms=tx.transmission_time_ms,
        encode_latency_ms=result.encode_latency_ms,
        decode_latency_ms=result.decode_latency_ms,
        keyword_recall=round(keyword_recall, 3),
        field_accuracy=field_accuracy,
        used_fallback=result.used_fallback,
    )


def summarize_evals(evals: list[SampleEval]) -> BenchmarkSummary:
    n = len(evals)
    if n == 0:
        raise ValueError("Cannot summarize empty eval list")
    field_accs = [e.field_accuracy for e in evals if e.field_accuracy is not None]
    avg_field = round(sum(field_accs) / len(field_accs), 3) if field_accs else None
    return BenchmarkSummary(
        codec_name=evals[0].codec_name,
        num_samples=n,
        avg_raw_bytes=round(sum(e.raw_bytes for e in evals) / n, 1),
        avg_compressed_bytes=round(sum(e.compressed_bytes for e in evals) / n, 1),
        avg_compression_ratio=round(sum(e.compression_ratio for e in evals) / n, 2),
        avg_air_time_1200bps_ms=round(sum(e.air_time_1200bps_ms for e in evals) / n, 1),
        avg_encode_latency_ms=round(sum(e.encode_latency_ms for e in evals) / n, 2),
        avg_decode_latency_ms=round(sum(e.decode_latency_ms for e in evals) / n, 2),
        avg_keyword_recall=round(sum(e.keyword_recall for e in evals) / n, 3),
        avg_field_accuracy=avg_field,
        fallback_rate=round(sum(1 for e in evals if e.used_fallback) / n, 3),
    )
