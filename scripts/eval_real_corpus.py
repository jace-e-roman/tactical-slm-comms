"""Benchmark classical compressors, Gilbert-Elliott burst channel, Ollama SLM, and mlx_lm arithmetic coding on 500 real ATCO2 + CrisisBench messages."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tactical_slm_comms.arithmetic_codec import MLXArithmeticCodec
from tactical_slm_comms.channel import GilbertElliottChannel
from tactical_slm_comms.compressor import RawCodec, ZlibCodec, LzmaCodec, RegexCodec, OllamaSemanticCodec


def boot_ci(vals: list[float], n_boot: int = 1000, seed: int = 42) -> list[float]:
    rng = random.Random(seed)
    n = len(vals)
    ms = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [round(ms[int(0.025 * n_boot)], 3), round(ms[int(0.975 * n_boot)], 3)]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    records = [json.loads(line) for line in (root / "data" / "real_corpus.jsonl").read_text().splitlines() if line.strip()]
    atco2 = [r for r in records if r["source"] == "ATCO2"]
    crisis = [r for r in records if r["source"] == "CrisisBench"]
    print(f"Loaded {len(records)} real messages ({len(atco2)} ATCO2, {len(crisis)} CrisisBench)", flush=True)

    ge_ch = GilbertElliottChannel(baud_rate_bps=1200, mtu_bytes=64, header_overhead_bytes=4)
    results_500: dict[str, dict] = {}

    for codec in (RawCodec(), ZlibCodec(), LzmaCodec(), RegexCodec()):
        for label, group in (("overall", records), ("ATCO2", atco2), ("CrisisBench", crisis)):
            ratios, sizes, raw_sizes, ge_air, ge_succ, ge_fec_air, ge_fec_fixed = [], [], [], [], [], [], []
            for i, r in enumerate(group):
                res = codec.run(r["text"])
                ratios.append(res.compression_ratio)
                sizes.append(res.compressed_bytes)
                raw_sizes.append(res.raw_bytes)
                if label == "overall":
                    tx_no = ge_ch.transmit_arq(res.payload, max_retries=10, use_fec=False, seed=500 + i)
                    tx_fec = ge_ch.transmit_arq(res.payload, max_retries=10, use_fec=True, seed=500 + i)
                    ge_air.append(tx_no["total_air_time_ms"])
                    ge_succ.append(int(tx_no["success"]))
                    ge_fec_air.append(tx_fec["total_air_time_ms"])
                    ge_fec_fixed.append(tx_fec["fec_corrected_bits"])
            entry = {
                "n": len(group),
                "avg_raw_bytes": round(sum(raw_sizes) / len(raw_sizes), 1),
                "avg_bytes": round(sum(sizes) / len(sizes), 1),
                "avg_ratio": round(sum(ratios) / len(ratios), 3),
                "ratio_ci95": boot_ci(ratios),
            }
            if label == "overall":
                entry["ge_no_fec_air_ms"] = round(sum(ge_air) / len(ge_air), 1)
                entry["ge_no_fec_success_rate"] = round(sum(ge_succ) / len(ge_succ), 3)
                entry["ge_fec_air_ms"] = round(sum(ge_fec_air) / len(ge_fec_air), 1)
                entry["ge_fec_bits_fixed"] = sum(ge_fec_fixed)
            results_500.setdefault(codec.name, {})[label] = entry

    # Balanced N=40 real subset (20 ATCO2 + 20 CrisisBench) for SLM semantic + lossless arithmetic coding
    subset = atco2[:20] + crisis[:20]
    print("Running slm:qwen3:1.7b on N=40 real subset (20 ATCO2 + 20 CrisisBench)...", flush=True)
    slm = OllamaSemanticCodec(model="qwen3:1.7b", reconstruct_with_llm=False)
    slm_rows = []
    for i, r in enumerate(subset):
        res = slm.run(r["text"])
        tx_fec = ge_ch.transmit_arq(res.payload, max_retries=10, use_fec=True, seed=500 + i)
        slm_rows.append({
            "source": r["source"],
            "raw_bytes": res.raw_bytes,
            "bytes": res.compressed_bytes,
            "ratio": res.compression_ratio,
            "enc_ms": res.encode_latency_ms,
            "fallback": res.used_fallback,
            "ge_fec_air_ms": tx_fec["total_air_time_ms"],
        })

    print("Running MLXArithmeticCodec (Llama-3.2-3B-Instruct-4bit) on N=40 real subset...", flush=True)
    arith = MLXArithmeticCodec()
    arith_rows = []
    for i, r in enumerate(subset):
        res = arith.run(r["text"], verify_decode=True)
        bpc = (res.compressed_bytes * 8.0) / max(len(r["text"]), 1)
        tx_fec = ge_ch.transmit_arq(res.payload, max_retries=10, use_fec=True, seed=500 + i)
        arith_rows.append({
            "source": r["source"],
            "raw_bytes": res.raw_bytes,
            "bytes": res.compressed_bytes,
            "ratio": res.compression_ratio,
            "bpc": bpc,
            "enc_ms": res.encode_latency_ms,
            "dec_ms": res.decode_latency_ms,
            "exact": (res.reconstructed_text == r["text"]),
            "ge_fec_air_ms": tx_fec["total_air_time_ms"],
        })

    def _agg(rows: list[dict], is_arith: bool = False) -> dict:
        rs = [x["ratio"] for x in rows]
        out = {
            "n": len(rows),
            "avg_raw_bytes": round(sum(x["raw_bytes"] for x in rows) / len(rows), 1),
            "avg_bytes": round(sum(x["bytes"] for x in rows) / len(rows), 1),
            "avg_ratio": round(sum(rs) / len(rs), 3),
            "ratio_ci95": boot_ci(rs),
            "avg_enc_ms": round(sum(x["enc_ms"] for x in rows) / len(rows), 1),
            "ge_fec_air_ms": round(sum(x["ge_fec_air_ms"] for x in rows) / len(rows), 1),
        }
        if is_arith:
            out["avg_bpc"] = round(sum(x["bpc"] for x in rows) / len(rows), 3)
            out["avg_dec_ms"] = round(sum(x["dec_ms"] for x in rows) / len(rows), 1)
            out["exact_rate"] = round(sum(1 for x in rows if x["exact"]) / len(rows), 3)
        else:
            out["fallback_rate"] = round(sum(1 for x in rows if x["fallback"]) / len(rows), 3)
        return out

    report = {
        "n_real_total": len(records),
        "gilbert_elliott_params": {
            "p_g2b": ge_ch.p_g2b,
            "p_b2g": ge_ch.p_b2g,
            "steady_state_bad": round(ge_ch.steady_state_bad, 3),
            "mean_burst_packets": round(ge_ch.mean_burst_packets, 2),
        },
        "full_500": results_500,
        "subset_40_slm_qwen3_1_7b": {
            "overall": _agg(slm_rows),
            "ATCO2": _agg([x for x in slm_rows if x["source"] == "ATCO2"]),
            "CrisisBench": _agg([x for x in slm_rows if x["source"] == "CrisisBench"]),
        },
        "subset_40_mlx_arith": {
            "overall": _agg(arith_rows, is_arith=True),
            "ATCO2": _agg([x for x in arith_rows if x["source"] == "ATCO2"], is_arith=True),
            "CrisisBench": _agg([x for x in arith_rows if x["source"] == "CrisisBench"], is_arith=True),
        },
    }
    out_path = root / "results" / "real_corpus_eval.json"
    out_path.write_text(json.dumps(report, indent=2))

    print("\n=== N=500 Real Corpus (Classical + Regex + Gilbert-Elliott) ===")
    for cname, d in results_500.items():
        ov = d["overall"]
        print(f"  {cname:<15} | Bytes={ov['avg_bytes']:>5.1f} | Ratio={ov['avg_ratio']:.2f}x {ov['ratio_ci95']} | GE+FEC Air={ov['ge_fec_air_ms']:>7.1f}ms | GE(noFEC)={ov['ge_no_fec_air_ms']:>7.1f}ms")
    print("\n=== N=40 Real Subset (20 ATCO2 + 20 CrisisBench) ===")
    print("  qwen3:1.7b  :", report["subset_40_slm_qwen3_1_7b"]["overall"])
    print("  mlx-arith   :", report["subset_40_mlx_arith"]["overall"])
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
