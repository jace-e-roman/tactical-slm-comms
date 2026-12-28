"""Build leak-free train/valid JSONL splits (data/lora_v2/) keeping messy TX-21..TX-40 strictly held out."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tactical_slm_comms.compressor import _EXTRACTION_SYSTEM_PROMPT
from tactical_slm_comms.dataset import TACTICAL_DATASET

_RNG = random.Random(2026)

_UNITS = ("ALPHA-1", "BRAVO-3", "CHARLIE-2", "DELTA-4", "VIPER-2", "HAWK-5", "NOMAD-6", "GHOST-1", "IRON-4", "SABER-3", "RAVEN-2", "TRITON-5")
_GRIDS = ("38SMB41201980", "38SMB55302210", "38SMB67403190", "38SMB72104450", "38SMB28905520", "38SMB90106110", "18SUJ23370651", "38SMB33407780")
_NUM_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 8: "eight", 10: "ten", 12: "twelve"}

_TEMPLATES = [
    ("SALUTE", "IMMEDIATE", 2, "hey this is {u_sp} over got eyes on {cnt_w} armored trucks moving east near {g} need anti tank asap", "{cnt}x armored E; req AT"),
    ("SALUTE", "PRIORITY", 2, "{u_sp} spotted roughly {cnt_w} enemy infantry setting up mortar tube near {g} request fire", "{cnt}x inf mortar; req fire"),
    ("MEDEVAC", "FLASH", 3, "{u_sp} nine line {cnt_w} urgent casualties bleeding bad need dustoff now at {g} lz hot", "{cnt}x urgent dustoff"),
    ("MEDEVAC", "IMMEDIATE", 2, "{u_sp} ied strike hit convoy {cnt_w} litter cases road blocked send helo to {g}", "{cnt}x litter IED; req helo"),
    ("EW_ALERT", "FLASH", 3, "{u_sp} warning heavy gps jamming knocking out {cnt_w} drones at {g} go inertial", "{cnt}x UAV lost GPS jam"),
    ("EW_ALERT", "PRIORITY", 2, "{u_sp} radio noise spiked suspect {cnt_w} spoofers on ridge {g} hop freqs", "{cnt}x spoofers; freq hop"),
    ("LOGISTICS", "ROUTINE", 0, "{u_sp} running low on ammo send {cnt_w} pallets five five six and water to {g} routine", "req {cnt}x ammo pallets"),
    ("LOGISTICS", "ROUTINE", 0, "{u_sp} fuel critical need {cnt_w} bladders diesel and batteries at {g} next drop", "req {cnt}x fuel/batt"),
    ("ISR_CONTACT", "IMMEDIATE", 3, "{u_sp} thermal feed shows {cnt_w} mobile radar launchers at {g} hold rotary corridor", "{cnt}x SAM radar; hold air"),
    ("ISR_CONTACT", "PRIORITY", 2, "{u_sp} sea track {cnt_w} fast attack boats closing on convoy at {g} shadowing", "{cnt}x fast boats closing"),
    ("SITREP", "ROUTINE", 0, "{u_sp} quiet sector all {cnt_w} personnel accounted for sensors green at {g} over", "{cnt}x pers green; quiet"),
    ("COMMAND", "FLASH", 3, "{u_sp} abort abort friendlies inside target compound {cnt_w} personnel at {g} hold fire", "ABORT {cnt}x friendlies"),
    ("COMMAND", "FLASH", 2, "all stations stop advance bridge collapsed {cnt_w} lane blocked at {g} {u_sp} hold north", "HALT bridge out {cnt}x lane"),
]


def _spell_unit(u: str) -> str:
    name, num = u.split("-")
    word = _NUM_WORDS.get(int(num), num)
    return f"{name.lower()} {word}"


def _make_row(text: str, mt: str, pr: str, unit: str, grid: str, threat: int, cnt: int, summary: str) -> dict:
    target = {
        "msg_type": mt,
        "priority": pr,
        "unit_id": unit,
        "grid": grid,
        "threat_level": threat,
        "entity_count": cnt,
        "summary_code": summary[:55],
    }
    return {
        "messages": [
            {"role": "system", "content": _EXTRACTION_SYSTEM_PROMPT},
            {"role": "user", "content": text},
            {"role": "assistant", "content": json.dumps(target)},
        ]
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parents[1] / "data" / "lora_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows: list[dict] = []
    # Include the 20 clean templated samples (TX-01..TX-20); TX-21..TX-40 stay strictly held out!
    for s in TACTICAL_DATASET:
        if s.regime == "clean":
            train_rows.append(
                _make_row(
                    s.raw_text,
                    s.expected_msg_type,
                    s.expected_priority,
                    s.expected_unit_id,
                    s.expected_grid,
                    s.expected_threat_level,
                    s.expected_entity_count,
                    s.raw_text[:55],
                )
            )

    def _gen_synthetic(n: int) -> list[dict]:
        rows = []
        for _ in range(n):
            mt, pr, threat, tmpl, sum_t = _RNG.choice(_TEMPLATES)
            u = _RNG.choice(_UNITS)
            g = _RNG.choice(_GRIDS)
            cnt = _RNG.choice(list(_NUM_WORDS.keys()))
            cnt_w = _NUM_WORDS[cnt] if _RNG.random() < 0.7 else str(cnt)
            u_sp = _spell_unit(u) if _RNG.random() < 0.7 else u
            text = tmpl.format(u_sp=u_sp, g=g, cnt_w=cnt_w)
            summary = sum_t.format(cnt=cnt)
            rows.append(_make_row(text, mt, pr, u, g, threat, cnt, summary))
        return rows

    train_rows.extend(_gen_synthetic(80))
    valid_rows = _gen_synthetic(20)
    _RNG.shuffle(train_rows)

    (out_dir / "train.jsonl").write_text("\n".join(json.dumps(r) for r in train_rows) + "\n")
    (out_dir / "valid.jsonl").write_text("\n".join(json.dumps(r) for r in valid_rows) + "\n")
    print(f"Wrote {len(train_rows)} train and {len(valid_rows)} valid rows to {out_dir} (TX-21..TX-40 strictly held out)")


if __name__ == "__main__":
    main()
