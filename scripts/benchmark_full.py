"""Benchmark native mlx_lm semantic codec (with/without RX LLM reconstruction) and lossless arithmetic coding."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tactical_slm_comms.arithmetic_codec import MLXArithmeticCodec
from tactical_slm_comms.channel import DDILChannel
from tactical_slm_comms.dataset import TACTICAL_DATASET
from tactical_slm_comms.evaluator import evaluate_fidelity, summarize_evals
from tactical_slm_comms.mlx_codec import MLXSemanticCodec


def main() -> None:
    channel = DDILChannel(baud_rate_bps=1200, mtu_bytes=64, header_overhead_bytes=4)
    results_dir = Path(__file__).resolve().parents[1] / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Native mlx_lm semantic extraction (20 samples, deterministic RX brief)
    print("Loading MLXSemanticCodec (Llama-3.2-3B-Instruct-4bit)...", flush=True)
    mlx_det = MLXSemanticCodec(reconstruct_with_llm=False)
    evals_det = [evaluate_fidelity(s, mlx_det.run(s.raw_text), channel) for s in TACTICAL_DATASET]
    sum_det = asdict(summarize_evals(evals_det))

    # 2. Native mlx_lm with full RX LLM reconstruction (8 samples)
    print("Benchmarking RX LLM reconstruction (8 samples)...", flush=True)
    mlx_rx = MLXSemanticCodec(reconstruct_with_llm=True)
    mlx_rx.model, mlx_rx.tokenizer = mlx_det.model, mlx_det.tokenizer
    evals_rx = [evaluate_fidelity(s, mlx_rx.run(s.raw_text), channel) for s in TACTICAL_DATASET[:8]]
    sum_rx = asdict(summarize_evals(evals_rx))
    sum_rx["codec_name"] = "mlx-slm:Llama-3.2-3B+RX-LLM"

    # 3. Lossless LLM Arithmetic Coding (8 samples, exact round-trip verification)
    print("Benchmarking Lossless MLXArithmeticCodec (8 samples)...", flush=True)
    arith = MLXArithmeticCodec()
    arith.model, arith.tokenizer = mlx_det.model, mlx_det.tokenizer
    arith_evals = []
    bpc_list = []
    exact_matches = 0
    for s in TACTICAL_DATASET[:8]:
        res = arith.run(s.raw_text, verify_decode=True)
        if res.reconstructed_text == s.raw_text:
            exact_matches += 1
        bpc = (res.compressed_bytes * 8.0) / len(s.raw_text)
        bpc_list.append(bpc)
        arith_evals.append(evaluate_fidelity(s, res, channel))
    sum_arith = asdict(summarize_evals(arith_evals))
    sum_arith["avg_bpc"] = round(sum(bpc_list) / len(bpc_list), 3)
    sum_arith["exact_lossless_rate"] = round(exact_matches / 8, 3)

    report = {
        "mlx_semantic_20": sum_det,
        "mlx_semantic_rx_llm_8": sum_rx,
        "mlx_arithmetic_lossless_8": sum_arith,
    }
    (results_dir / "mlx_full_benchmark.json").write_text(json.dumps(report, indent=2))

    print("\n=== Native MLX Benchmark Summary ===")
    for k, v in report.items():
        print(
            f"{k:<28} | AvgBytes: {v['avg_compressed_bytes']:>5.1f} | "
            f"Ratio: {v['avg_compression_ratio']:>4.2f}x | Enc: {v['avg_encode_latency_ms']:>7.1f} ms | "
            f"Dec: {v['avg_decode_latency_ms']:>7.1f} ms | KW: {v['avg_keyword_recall']:.3f} | "
            f"FieldAcc: {v['avg_field_accuracy']}"
        )
    print(f"Lossless Arithmetic BPC: {sum_arith['avg_bpc']} | Exact round-trip: {sum_arith['exact_lossless_rate']*100:.1f}%")


if __name__ == "__main__":
    main()
