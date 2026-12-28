"""Fetch 500 real radio/crisis text messages from Hugging Face (ATCO2 + CrisisBench) without downloading audio."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path


def fetch_rows(dataset: str, config: str, split: str, target_count: int, text_keys: tuple[str, ...]) -> list[str]:
    out: list[str] = []
    offset = 0
    batch = 100
    while len(out) < target_count:
        params = urllib.parse.urlencode({
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": offset,
            "length": batch,
        })
        url = f"https://datasets-server.huggingface.co/rows?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "tactical-slm-comms/0.1"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        rows = data.get("rows", [])
        if not rows:
            break
        for r in rows:
            row = r.get("row", {})
            txt = ""
            for k in text_keys:
                v = row.get(k)
                if isinstance(v, str) and v.strip():
                    txt = v.strip()
                    break
            # Filter for realistic message lengths (40..320 chars)
            if 40 <= len(txt) <= 320:
                out.append(txt)
                if len(out) >= target_count:
                    break
        offset += batch
        if offset > 1500:
            break
    return out


def main() -> None:
    out_path = Path(__file__).resolve().parents[1] / "data" / "real_corpus.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("Fetching ATCO2 VHF radio transcripts via HF rows API...", flush=True)
    atco2_texts = fetch_rows(
        "jlvdoorn/atco2-asr", "default", "train", 250, ("text", "transcription", "sentence")
    )
    print(f"  Got {len(atco2_texts)} ATCO2 transcripts", flush=True)

    print("Fetching CrisisBench-english urgent crisis messages via HF rows API...", flush=True)
    crisis_texts = fetch_rows(
        "QCRI/CrisisBench-english", "humanitarian", "test", 250, ("tweet_text", "text")
    )
    print(f"  Got {len(crisis_texts)} CrisisBench messages", flush=True)

    records = []
    for i, t in enumerate(atco2_texts, 1):
        records.append({"id": f"ATCO2-{i:03d}", "source": "ATCO2", "text": t})
    for i, t in enumerate(crisis_texts, 1):
        records.append({"id": f"CRISIS-{i:03d}", "source": "CrisisBench", "text": t})

    out_path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    print(f"Saved {len(records)} real messages to {out_path}")


if __name__ == "__main__":
    main()
