"""Evaluate Base Llama-3.2-3B-Instruct-4bit vs. LoRA-adapted adapter on strictly held-out messy/ASR TX-21..TX-40."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tactical_slm_comms.channel import DDILChannel
from tactical_slm_comms.dataset import TACTICAL_DATASET
from tactical_slm_comms.evaluator import evaluate_fidelity
from tactical_slm_comms.mlx_codec import MLXSemanticCodec


def boot_ci(vals: list[float], n_boot: int = 1000, seed: int = 42) -> list[float]:
    rng = random.Random(seed)
    n = len(vals)
    ms = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return [round(ms[int(0.025 * n_boot)], 3), round(ms[int(0.975 * n_boot)], 3)]


def run_codec(codec: MLXSemanticCodec, samples, ch: DDILChannel) -> dict:
    f_accs, kw_recs, ratios, bytes_l, enc_l, fbs = [], [], [], [], [], []
    for s in samples:
        res = codec.run(s.raw_text)
        ev = evaluate_fidelity(s, res, ch)
        f_accs.append(ev.field_accuracy)
        kw_recs.append(ev.keyword_recall)
        ratios.append(ev.compression_ratio)
        bytes_l.append(ev.compressed_bytes)
        enc_l.append(ev.encode_latency_ms)
        fbs.append(int(ev.used_fallback))
    return {
        "name": codec.name,
        "n": len(samples),
        "avg_bytes": round(sum(bytes_l) / len(bytes_l), 1),
        "avg_ratio": round(sum(ratios) / len(ratios), 2),
        "avg_enc_ms": round(sum(enc_l) / len(enc_l), 1),
        "avg_kw_recall": round(sum(kw_recs) / len(kw_recs), 3),
        "avg_field_acc": round(sum(f_accs) / len(f_accs), 3),
        "field_acc_ci95": boot_ci(f_accs),
        "fallback_rate": round(sum(fbs) / len(fbs), 3),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    held_out = [s for s in TACTICAL_DATASET if s.regime == "messy"]
    ch = DDILChannel(baud_rate_bps=1200)

    model_id = (
        str(sorted(Path("/Users/romano/.cache/huggingface/hub/models--mlx-community--Llama-3.2-3B-Instruct-4bit/snapshots").iterdir())[0])
    )
    print(f"Evaluating Base Llama-3.2-3B-Instruct-4bit on {len(held_out)} held-out messy/ASR samples...", flush=True)
    base_codec = MLXSemanticCodec(model_id=model_id, reconstruct_with_llm=False)
    base_codec.name = "mlx-slm:Llama-3.2-3B-base"
    base_res = run_codec(base_codec, held_out, ch)
    print("  Base:", base_res, flush=True)

    adapter_dir = str(root / "adapters" / "tactical_lora")
    print(f"Evaluating LoRA-adapted model ({adapter_dir}) on {len(held_out)} held-out messy/ASR samples...", flush=True)
    lora_codec = MLXSemanticCodec(model_id=model_id, adapter_path=adapter_dir, reconstruct_with_llm=False)
    lora_codec.name = "mlx-slm:Llama-3.2-3B+lora"
    lora_res = run_codec(lora_codec, held_out, ch)
    print("  LoRA:", lora_res, flush=True)

    out_path = root / "results" / "lora_eval.json"
    out_path.write_text(json.dumps({"held_out_split": "TX-21..TX-40 (messy/ASR)", "base": base_res, "lora": lora_res}, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
