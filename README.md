# Tactical SLM Comms

**Small Language Models for Low-Bandwidth Tactical Communications (DDIL Semantic Compression & Edge Reconstruction)**

In Denied, Degraded, Intermittent, and Limited-bandwidth (DDIL) tactical environments (e.g., 300–2400 bps HF/VHF radio or constrained SATCOM bursts), sending raw natural-language SITREPs, SALUTE reports, or MEDEVAC requests wastes precious air-time, and standard lossless compressors (`zlib`, `lzma`) struggle on short (<300-byte) messages.

`tactical-slm-comms` implements and benchmarks **SLM-assisted semantic compression**:
1. **Edge TX Encoding (`OllamaSemanticCodec`)**: A local Small Language Model (e.g., `qwen3:1.7b`, `qwen3:4b-instruct-2507-q4_K_M`) distills unstructured tactical prose into a strict `TacticalFrame` schema (`msg_type`, `priority`, `unit_id`, `grid`, `threat_level`, `entity_count`, `summary_code`).
2. **Compact Binary Wire Codec (`schema.py`)**: Bit-packs the `TacticalFrame` into a binary packet with adaptive zlib summary compression and a `CRC-16-CCITT` integrity trailer.
3. **DDIL Channel Simulator (`channel.py`)**: Simulates MTU fragmentation, packet headers, baud-rate air-time, packet loss, and bit errors.
4. **Fidelity & Latency Evaluation (`evaluator.py`)**: Measures compression ratio, wire bytes, transmission air-time at 1200 bps, edge inference latency, keyword recall, and structured field accuracy.

## Quick Start

```bash
# Run unit tests (8/8 passing)
python3 -m unittest discover -s tests -v

# Run 20-sample compression benchmark against local Ollama SLMs
python3 scripts/run_benchmark.py --models qwen3:1.7b --baud 1200

# Run DDIL contested-link stress test (packet loss + BER + Hamming(7,4) FEC + ARQ)
python3 scripts/stress_test_ddil.py
```

## Benchmark Results (20 Tactical Samples @ 1200 bps)

| Codec | Avg Bytes | Ratio | Clean Air-Time | Contested Air-Time (20% Loss + FEC) | Field Accuracy |
|---|---:|---:|---:|---:|---:|
| `raw-utf8` | 212.3 | 1.00x | 1519.3 ms | 3551.3 ms | n/a |
| `zlib-9` | 178.1 | 1.19x | 1268.3 ms | 2990.0 ms | n/a |
| `lzma` | 249.8 | 0.85x | 1776.0 ms | 4261.3 ms | n/a |
| **`slm:qwen3:1.7b`** | **89.0** | **2.59x** | **644.0 ms** | **1484.0 ms** | **0.990** |

![Clean 1200 bps Air-Time](results/airtime_clean_1200bps.svg)
![Contested 1200 bps Air-Time](results/airtime_contested_fec.svg)

