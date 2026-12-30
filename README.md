# Tactical SLM Comms

[![Tests](https://github.com/jace-e-roman/tactical-slm-comms/actions/workflows/tests.yml/badge.svg)](https://github.com/jace-e-roman/tactical-slm-comms/actions/workflows/tests.yml)

**Small Language Models for Low-Bandwidth Tactical Communications (DDIL Semantic Compression & Edge Reconstruction)**

In Denied, Degraded, Intermittent, and Limited-bandwidth (DDIL) tactical environments (e.g., 300–2400 bps HF/VHF radio or constrained SATCOM bursts), sending raw natural-language SITREPs, SALUTE reports, or MEDEVAC requests wastes precious air-time, and standard lossless compressors (`zlib`, `lzma`) struggle on short (<300-byte) messages.

`tactical-slm-comms` implements and benchmarks **SLM-assisted semantic compression**:
1. **Edge TX Encoding (`OllamaSemanticCodec`)**: A local Small Language Model (e.g., `qwen3:1.7b`, `qwen3:4b-instruct-2507-q4_K_M`) distills unstructured tactical prose into a strict `TacticalFrame` schema (`msg_type`, `priority`, `unit_id`, `grid`, `threat_level`, `entity_count`, `summary_code`).
2. **Compact Binary Wire Codec (`schema.py`)**: Bit-packs the `TacticalFrame` into a binary packet with adaptive zlib summary compression and a `CRC-16-CCITT` integrity trailer.
3. **DDIL Channel Simulator (`channel.py`)**: Simulates MTU fragmentation, packet headers, baud-rate air-time, packet loss, and bit errors.
4. **Fidelity & Latency Evaluation (`evaluator.py`)**: Measures compression ratio, wire bytes, transmission air-time at 1200 bps, edge inference latency, keyword recall, and structured field accuracy.

## Quick Start

```bash
# Install (add the mlx extra on Apple silicon to run the models)
pip install -e .
pip install -e ".[mlx]"

# Run unit tests (no model or GPU needed)
python3 -m unittest discover -s tests -v

# Run full N=40 evaluation (clean vs messy/ASR, bootstrap CIs, crossover, arithmetic fragility)
python3 scripts/run_full_paper_eval.py

# Regenerate vector PDF figures for manuscript
python3 scripts/generate_paper_figures.py
```

## Key Results (N=40 Tactical Benchmark @ 1200 bps, Apple M5 / 16 GB)

- **Regex vs. SLM (`qwen3:1.7b`):** On clean templated reports ($N=20$), `regex-baseline` gets `0.750` field accuracy vs. `qwen3:1.7b`'s `0.990`. On messy/ASR-noisy voice transcripts ($N=20$), `regex-baseline` collapses to **`0.300`**, while `qwen3:1.7b` retains **`0.680`** (**2.27× higher**, 0% fallback).
- **Contested 1200 bps (20% loss + BER=0.002 + Hamming FEC + ARQ):** `qwen3:1.7b` cuts RF air-time in half (**`1584.0 ms`** vs. **`3220.0 ms`** raw) and beats raw UTF-8 and `zlib-9` end-to-end (**`2664.0 ms`** total incl. `1080.0 ms` encode).
- **Lossless `mlx_lm` Arithmetic Coding (`Llama-3.2-3B-Instruct-4bit`, $N=8$):** **`4.71×`** compression (**`1.711` BPC**, **`47.6 B`** avg, **`100%`** exact round-trip). A single midpoint bit flip drops character match to **`33.9%–42.8%`**, confirming CRC/FEC framing is mandatory.
- **Manuscript:** 5-page camera-ready PDF with 4 vector figures, real WGS84 MGRS projection, verified BibTeX references, and Limitations at [manuscript/main.pdf](manuscript/main.pdf).


## License

The code is under the [MIT License](LICENSE). The ATCO2 and CrisisBench messages in `data/real_corpus.jsonl` and the Llama 3.2 model behind the adapter keep their own terms. The manuscript and logos are not covered.
