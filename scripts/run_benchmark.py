"""Run end-to-end tactical low-bandwidth compression benchmark against local Ollama SLMs."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tactical_slm_comms.channel import DDILChannel
from tactical_slm_comms.compressor import RawCodec, ZlibCodec, LzmaCodec, OllamaSemanticCodec
from tactical_slm_comms.dataset import TACTICAL_DATASET
from tactical_slm_comms.evaluator import evaluate_fidelity, summarize_evals


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark tactical low-bandwidth SLM semantic compression.")
    parser.add_argument(
        "--models",
        nargs="*",
        default=["qwen3:1.7b", "qwen3:4b-instruct-2507-q4_K_M"],
        help="Ollama model tags to benchmark alongside raw/zlib/lzma baselines.",
    )
    parser.add_argument("--baud", type=int, default=1200, help="Simulated tactical link baud rate (bps).")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "benchmark_summary.json",
    )
    args = parser.parse_args()

    channel = DDILChannel(baud_rate_bps=args.baud, mtu_bytes=64, header_overhead_bytes=4)
    codecs = [RawCodec(), ZlibCodec(), LzmaCodec()]
    for m in args.models:
        codecs.append(OllamaSemanticCodec(model=m, reconstruct_with_llm=False))

    summaries = []
    all_evals = []

    for codec in codecs:
        print(f"Running {codec.name} on {len(TACTICAL_DATASET)} tactical samples...", flush=True)
        codec_evals = []
        for sample in TACTICAL_DATASET:
            res = codec.run(sample.raw_text)
            ev = evaluate_fidelity(sample, res, channel)
            codec_evals.append(ev)
            all_evals.append(asdict(ev))
        summary = summarize_evals(codec_evals)
        summaries.append(asdict(summary))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({"baud_rate_bps": args.baud, "summaries": summaries, "samples": all_evals}, indent=2)
    )

    print("\n=== Tactical Low-Bandwidth Compression Benchmark ===")
    print(f"Channel: {args.baud} bps | MTU: 64B (+4B hdr) | Samples: {len(TACTICAL_DATASET)}\n")
    header = (
        f"{'Codec':<34} | {'Avg Bytes':>9} | {'Ratio':>6} | "
        f"{'AirTime(ms)':>11} | {'Enc(ms)':>9} | {'KW Recall':>9} | {'Field Acc':>9}"
    )
    print(header)
    print("-" * len(header))
    for s in summaries:
        fa = f"{s['avg_field_accuracy']:.3f}" if s["avg_field_accuracy"] is not None else "  n/a"
        print(
            f"{s['codec_name']:<34} | {s['avg_compressed_bytes']:>9.1f} | {s['avg_compression_ratio']:>5.2f}x | "
            f"{s['avg_air_time_1200bps_ms']:>11.1f} | {s['avg_encode_latency_ms']:>9.1f} | "
            f"{s['avg_keyword_recall']:>9.3f} | {fa:>9}"
        )


if __name__ == "__main__":
    main()
