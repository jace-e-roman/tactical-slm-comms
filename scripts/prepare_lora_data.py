"""Generate chat-formatted JSONL train/valid splits for mlx_lm LoRA tactical extraction fine-tuning."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tactical_slm_comms.compressor import _EXTRACTION_SYSTEM_PROMPT
from tactical_slm_comms.dataset import TACTICAL_DATASET


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "data" / "lora"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for s in TACTICAL_DATASET:
        target = {
            "msg_type": s.expected_msg_type,
            "priority": s.expected_priority,
            "unit_id": s.expected_unit_id,
            "grid": s.expected_grid,
            "threat_level": s.expected_threat_level,
            "entity_count": s.expected_entity_count,
            "summary_code": s.raw_text[:55],
        }
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": _EXTRACTION_SYSTEM_PROMPT},
                    {"role": "user", "content": s.raw_text},
                    {"role": "assistant", "content": json.dumps(target)},
                ]
            }
        )

    train_rows = rows[:16]
    valid_rows = rows[16:]

    (out_dir / "train.jsonl").write_text("\n".join(json.dumps(r) for r in train_rows) + "\n")
    (out_dir / "valid.jsonl").write_text("\n".join(json.dumps(r) for r in valid_rows) + "\n")
    print(f"Wrote {len(train_rows)} train and {len(valid_rows)} valid examples to {out_dir}")


if __name__ == "__main__":
    main()
