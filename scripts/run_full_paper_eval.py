"""Comprehensive N=40 evaluation (clean vs messy/ASR), bootstrap CIs, crossover latency, and arithmetic bit-flip fragility."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tactical_slm_comms.arithmetic_codec import MLXArithmeticCodec
from tactical_slm_comms.channel import DDILChannel
from tactical_slm_comms.compressor import RawCodec, ZlibCodec, LzmaCodec, RegexCodec, OllamaSemanticCodec
from tactical_slm_comms.dataset import TACTICAL_DATASET
from tactical_slm_comms.evaluator import evaluate_fidelity


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 42) -> list[float]:
    if not values:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot)]
    return [round(lo, 3), round(hi, 3)]


def summarize_group(rows: list[dict]) -> dict:
    n = len(rows)
    ratios = [r["compression_ratio"] for r in rows]
    f_accs = [r["field_accuracy"] for r in rows if r["field_accuracy"] is not None]
    return {
        "n": n,
        "avg_raw_bytes": round(sum(r["raw_bytes"] for r in rows) / n, 1),
        "avg_compressed_bytes": round(sum(r["compressed_bytes"] for r in rows) / n, 1),
        "avg_compression_ratio": round(sum(ratios) / n, 2),
        "ratio_ci95": bootstrap_ci(ratios),
        "avg_encode_ms": round(sum(r["encode_latency_ms"] for r in rows) / n, 2),
        "avg_decode_ms": round(sum(r["decode_latency_ms"] for r in rows) / n, 2),
        "avg_kw_recall": round(sum(r["keyword_recall"] for r in rows) / n, 3),
        "avg_field_acc": round(sum(f_accs) / len(f_accs), 3) if f_accs else None,
        "field_acc_ci95": bootstrap_ci(f_accs) if f_accs else None,
        "fallback_rate": round(sum(1 for r in rows if r["used_fallback"]) / n, 3),
    }


def main() -> None:
    results_dir = Path(__file__).resolve().parents[1] / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    ch1200 = DDILChannel(baud_rate_bps=1200, mtu_bytes=64, header_overhead_bytes=4)
    codecs = [
        RawCodec(),
        ZlibCodec(),
        LzmaCodec(),
        RegexCodec(),
        OllamaSemanticCodec(model="qwen3:1.7b", reconstruct_with_llm=False),
    ]

    all_payloads: dict[str, list[bytes]] = {}
    codec_summaries: dict[str, dict] = {}
    codec_enc_ms: dict[str, float] = {}

    for codec in codecs:
        print(f"Running {codec.name} on {len(TACTICAL_DATASET)} samples...", flush=True)
        rows = []
        payloads = []
        for s in TACTICAL_DATASET:
            res = codec.run(s.raw_text)
            payloads.append(res.payload)
            ev = evaluate_fidelity(s, res, ch1200)
            rows.append({
                "sample_id": s.sample_id,
                "regime": s.regime,
                "raw_bytes": ev.raw_bytes,
                "compressed_bytes": ev.compressed_bytes,
                "compression_ratio": ev.compression_ratio,
                "encode_latency_ms": ev.encode_latency_ms,
                "decode_latency_ms": ev.decode_latency_ms,
                "keyword_recall": ev.keyword_recall,
                "field_accuracy": ev.field_accuracy,
                "used_fallback": ev.used_fallback,
            })
        all_payloads[codec.name] = payloads
        clean_rows = [r for r in rows if r["regime"] == "clean"]
        messy_rows = [r for r in rows if r["regime"] == "messy"]
        ov = summarize_group(rows)
        codec_enc_ms[codec.name] = ov["avg_encode_ms"]
        codec_summaries[codec.name] = {
            "overall": ov,
            "clean": summarize_group(clean_rows),
            "messy": summarize_group(messy_rows),
        }

    # Compute-vs-Bandwidth Crossover across baud rates (Clean & Contested 20% loss + BER=0.002 + Hamming FEC)
    baud_rates = [300, 600, 1200, 2400, 9600]
    crossover: dict[str, dict] = {"baud_rates": baud_rates, "clean": {}, "contested": {}}
    for label, loss, ber, use_fec in [
        ("clean", 0.0, 0.0, False),
        ("contested", 0.20, 0.002, True),
    ]:
        for cname in ("raw-utf8", "zlib-9", "lzma", "regex-baseline", "slm:qwen3:1.7b"):
            air_list = []
            tot_list = []
            bits_fixed = 0
            for baud in baud_rates:
                ch = DDILChannel(
                    baud_rate_bps=baud,
                    mtu_bytes=64,
                    header_overhead_bytes=4,
                    packet_loss_rate=loss,
                    bit_error_rate=ber,
                )
                ats = []
                bf = 0
                for i, p in enumerate(all_payloads[cname]):
                    tx = ch.transmit_arq(p, max_retries=6, use_fec=use_fec, seed=200 + i)
                    ats.append(tx["total_air_time_ms"])
                    bf += tx["fec_corrected_bits"]
                avg_air = round(sum(ats) / len(ats), 1)
                avg_tot = round(avg_air + codec_enc_ms[cname], 1)
                air_list.append(avg_air)
                tot_list.append(avg_tot)
                if baud == 1200:
                    bits_fixed = bf
            crossover[label][cname] = {
                "air_time_ms": air_list,
                "total_e2e_ms": tot_list,
                "fec_bits_fixed_at_1200": bits_fixed,
            }

    # Arithmetic Coding Bit-Flip Fragility Check (4 samples)
    print("Running 1-bit flip fragility check on MLXArithmeticCodec (4 samples)...", flush=True)
    arith = MLXArithmeticCodec()
    fragility_results = []
    for s in TACTICAL_DATASET[:4]:
        res = arith.run(s.raw_text, verify_decode=True)
        # Flip 1 bit in the middle of the compressed bitstream (skipping 2-byte length header)
        corrupted = bytearray(res.payload)
        mid = 2 + (len(corrupted) - 2) // 2
        corrupted[mid] ^= 0x01
        dec_provider = arith._make_stepper()
        from tactical_slm_comms.arithmetic_codec import arithmetic_decode_tokens
        bad_tokens = arithmetic_decode_tokens(bytes(corrupted), dec_provider, arith.vocab_size)
        bad_text = arith.tokenizer.decode(bad_tokens)
        # Character-level match vs exact original
        min_len = min(len(s.raw_text), len(bad_text))
        char_acc = sum(1 for i in range(min_len) if s.raw_text[i] == bad_text[i]) / max(len(s.raw_text), 1)
        fragility_results.append({
            "sample_id": s.sample_id,
            "clean_exact_match": (res.reconstructed_text == s.raw_text),
            "corrupted_char_match_pct": round(char_acc * 100.0, 1),
            "payload_bytes": len(res.payload),
        })

    report = {
        "n_total": len(TACTICAL_DATASET),
        "n_clean": 20,
        "n_messy": 20,
        "codecs": codec_summaries,
        "crossover": crossover,
        "arith_bit_flip_fragility": fragility_results,
    }
    out_path = results_dir / "paper_eval_n40.json"
    out_path.write_text(json.dumps(report, indent=2))

    print("\n=== N=40 Overall / Clean vs Messy Summary ===")
    for cname, data in codec_summaries.items():
        ov = data["overall"]
        cl = data["clean"]
        ms = data["messy"]
        print(
            f"{cname:<16} | Bytes={ov['avg_compressed_bytes']:>5.1f} | Ratio={ov['avg_compression_ratio']:.2f}x "
            f"{ov['ratio_ci95']} | Enc={ov['avg_encode_ms']:>6.1f}ms | "
            f"FA(all)={ov['avg_field_acc']} (clean={cl['avg_field_acc']}, messy={ms['avg_field_acc']}) | "
            f"FB={ov['fallback_rate']}"
        )
    print("\n=== Contested 1200 bps Total E2E (Encode + AirTime) ===")
    for cname in ("raw-utf8", "zlib-9", "lzma", "regex-baseline", "slm:qwen3:1.7b"):
        idx = baud_rates.index(1200)
        d = crossover["contested"][cname]
        print(f"  {cname:<16} | Air={d['air_time_ms'][idx]:>7.1f}ms | E2E={d['total_e2e_ms'][idx]:>7.1f}ms | FEC fixed={d['fec_bits_fixed_at_1200']}")
    print("\n=== Arithmetic 1-Bit Flip Fragility (4 samples) ===")
    for f in fragility_results:
        print(f"  {f['sample_id']}: clean_exact={f['clean_exact_match']}, corrupted_char_match={f['corrupted_char_match_pct']}%")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
