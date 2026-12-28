"""Generate crisp, publication-grade vector PDF figures from saved JSON benchmark results."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = ROOT / "manuscript" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)


def _svg_to_pdf(svg_str: str, stem: str) -> None:
    svg_path = FIGS / f"{stem}.svg"
    pdf_path = FIGS / f"{stem}.pdf"
    svg_path.write_text(svg_str)
    subprocess.run(["/opt/homebrew/bin/rsvg-convert", "-f", "pdf", str(svg_path), "-o", str(pdf_path)], check=True)
    print(f"Wrote {pdf_path.name}")


def fig_regex_vs_slm(eval_data: dict) -> None:
    reg = eval_data["codecs"]["regex-baseline"]
    slm = eval_data["codecs"]["slm:qwen3:1.7b"]
    groups = [
        ("Clean (N=20)", reg["clean"], slm["clean"]),
        ("Messy / ASR (N=20)", reg["messy"], slm["messy"]),
        ("Overall (N=40)", reg["overall"], slm["overall"]),
    ]
    W, H = 560, 285
    x0, y0, pw, ph = 65, 38, 460, 195
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="280" y="22" text-anchor="middle" font-family="Helvetica Neue, Helvetica, sans-serif" font-size="13" font-weight="700" fill="#111">Structured Field Accuracy: Rule-Based Regex vs. qwen3:1.7b</text>',
    ]
    for tick in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y = y0 + ph - tick * ph
        svg.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        svg.append(f'<text x="{x0-8}" y="{y+4:.1f}" text-anchor="end" font-family="Helvetica Neue, sans-serif" font-size="10" fill="#555">{tick:.2f}</text>')
    svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="#222" stroke-width="1.2"/>')
    svg.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="#222" stroke-width="1.2"/>')

    slot = pw / len(groups)
    bw = 42
    for i, (label, r_d, s_d) in enumerate(groups):
        cx = x0 + slot * (i + 0.5)
        for off, d, color in [(-bw - 4, r_d, "#9ca3af"), (4, s_d, "#d95f02")]:
            val = d["avg_field_acc"]
            ci_lo, ci_hi = d["field_acc_ci95"]
            bh = val * ph
            bx = cx + off
            by = y0 + ph - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{color}" rx="2"/>')
            # Error bar (95% bootstrap CI)
            ylo = y0 + ph - ci_hi * ph
            yhi = y0 + ph - ci_lo * ph
            mx = bx + bw / 2
            svg.append(f'<line x1="{mx:.1f}" y1="{ylo:.1f}" x2="{mx:.1f}" y2="{yhi:.1f}" stroke="#111" stroke-width="1.3"/>')
            svg.append(f'<line x1="{mx-5:.1f}" y1="{ylo:.1f}" x2="{mx+5:.1f}" y2="{ylo:.1f}" stroke="#111" stroke-width="1.3"/>')
            svg.append(f'<line x1="{mx-5:.1f}" y1="{yhi:.1f}" x2="{mx+5:.1f}" y2="{yhi:.1f}" stroke="#111" stroke-width="1.3"/>')
            svg.append(f'<text x="{mx:.1f}" y="{ylo-5:.1f}" text-anchor="middle" font-family="Helvetica Neue, sans-serif" font-size="10" font-weight="600" fill="#111">{val:.2f}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{y0+ph+16}" text-anchor="middle" font-family="Helvetica Neue, sans-serif" font-size="11" fill="#222">{label}</text>')

    # Legend
    svg.append('<rect x="155" y="260" width="12" height="10" fill="#9ca3af" rx="1"/>')
    svg.append('<text x="172" y="269" font-family="Helvetica Neue, sans-serif" font-size="10.5" fill="#222">regex-baseline (0.04 ms)</text>')
    svg.append('<rect x="315" y="260" width="12" height="10" fill="#d95f02" rx="1"/>')
    svg.append('<text x="332" y="269" font-family="Helvetica Neue, sans-serif" font-size="10.5" fill="#222">slm:qwen3:1.7b (1.08 s)</text>')
    svg.append("</svg>")
    _svg_to_pdf("\n".join(svg), "fig_regex_vs_slm")


def fig_compression_ratio(eval_data: dict, mlx_data: dict) -> None:
    rows = [
        ("lzma (N=40)", eval_data["codecs"]["lzma"]["overall"]["avg_compression_ratio"], "#b91c1c"),
        ("raw-utf8 (N=40)", 1.0, "#9ca3af"),
        ("zlib-9 (N=40)", eval_data["codecs"]["zlib-9"]["overall"]["avg_compression_ratio"], "#6b7280"),
        ("regex-baseline (N=40)", eval_data["codecs"]["regex-baseline"]["overall"]["avg_compression_ratio"], "#60a5fa"),
        ("qwen3:1.7b (N=40)", eval_data["codecs"]["slm:qwen3:1.7b"]["overall"]["avg_compression_ratio"], "#d95f02"),
        ("qwen3:1.7b clean (N=20)", eval_data["codecs"]["slm:qwen3:1.7b"]["clean"]["avg_compression_ratio"], "#ea580c"),
        ("mlx Llama-3.2-3B sem. (N=20)", mlx_data["mlx_semantic_20"]["avg_compression_ratio"], "#2563eb"),
        ("mlx-arith lossless (N=8)", mlx_data["mlx_arithmetic_lossless_8"]["avg_compression_ratio"], "#15803d"),
    ]
    W, H = 560, 275
    x0, y0, pw, ph = 188, 38, 325, 200
    max_v = 5.2
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="280" y="22" text-anchor="middle" font-family="Helvetica Neue, sans-serif" font-size="13" font-weight="700" fill="#111">Compression Ratio Across Paradigms (Higher is Better)</text>',
    ]
    for tick in [0, 1, 2, 3, 4, 5]:
        x = x0 + (tick / max_v) * pw
        dash = ' stroke-dasharray="3,3"' if tick == 1 else ""
        stroke = "#111" if tick == 1 else "#e5e7eb"
        svg.append(f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0+ph}" stroke="{stroke}" stroke-width="1"{dash}/>')
        svg.append(f'<text x="{x:.1f}" y="{y0+ph+14}" text-anchor="middle" font-family="Helvetica Neue, sans-serif" font-size="10" fill="#555">{tick}x</text>')
    rh = ph / len(rows)
    for i, (label, val, color) in enumerate(rows):
        y = y0 + i * rh + 4
        bh = rh - 8
        bw = (val / max_v) * pw
        svg.append(f'<text x="{x0-8}" y="{y+bh/2+3.5:.1f}" text-anchor="end" font-family="Helvetica Neue, sans-serif" font-size="10.2" fill="#222">{label}</text>')
        svg.append(f'<rect x="{x0}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{color}" rx="2"/>')
        svg.append(
            f'<text x="{x0+bw+6:.1f}" y="{y+bh/2+3.5:.1f}" font-family="Helvetica Neue, sans-serif" '
            f'font-size="10" font-weight="600" fill="#111" stroke="#ffffff" stroke-width="3" paint-order="stroke">{val:.2f}x</text>'
        )
    svg.append(f'<text x="{x0+pw/2:.1f}" y="{H-6}" text-anchor="middle" font-family="Helvetica Neue, sans-serif" font-size="10.5" fill="#444">Compression Ratio (raw bytes / wire bytes)</text>')
    svg.append("</svg>")
    _svg_to_pdf("\n".join(svg), "fig_compression_ratio")


def fig_airtime_contested(eval_data: dict) -> None:
    idx = eval_data["crossover"]["baud_rates"].index(1200)
    names = ["lzma", "raw-utf8", "zlib-9", "qwen3:1.7b"]
    keys = ["lzma", "raw-utf8", "zlib-9", "slm:qwen3:1.7b"]
    W, H = 560, 275
    x0, y0, pw, ph = 68, 38, 460, 185
    max_v = 4500.0
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="280" y="22" text-anchor="middle" font-family="Helvetica Neue, sans-serif" font-size="13" font-weight="700" fill="#111">RF Air-Time at 1200 bps: Clean vs. Contested (N=40, Lower is Better)</text>',
    ]
    for tick in [0, 1000, 2000, 3000, 4000]:
        y = y0 + ph - (tick / max_v) * ph
        svg.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        svg.append(f'<text x="{x0-8}" y="{y+3.5:.1f}" text-anchor="end" font-family="Helvetica Neue, sans-serif" font-size="10" fill="#555">{tick}</text>')
    svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="#222" stroke-width="1.2"/>')
    svg.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="#222" stroke-width="1.2"/>')
    slot = pw / len(names)
    bw = 34
    for i, (lbl, k) in enumerate(zip(names, keys)):
        cx = x0 + slot * (i + 0.5)
        v_clean = eval_data["crossover"]["clean"][k]["air_time_ms"][idx]
        v_cont = eval_data["crossover"]["contested"][k]["air_time_ms"][idx]
        for off, v, col in [(-bw - 2, v_clean, "#93c5fd"), (2, v_cont, "#1d4ed8")]:
            bh = (v / max_v) * ph
            bx, by = cx + off, y0 + ph - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" fill="{col}" rx="2"/>')
            svg.append(f'<text x="{bx+bw/2:.1f}" y="{by-4:.1f}" text-anchor="middle" font-family="Helvetica Neue, sans-serif" font-size="9.5" fill="#111">{v:.0f}</text>')
        svg.append(f'<text x="{cx:.1f}" y="{y0+ph+16}" text-anchor="middle" font-family="Helvetica Neue, sans-serif" font-size="11" fill="#222">{lbl}</text>')
    svg.append('<text x="16" y="135" transform="rotate(-90 16 135)" text-anchor="middle" font-family="Helvetica Neue, sans-serif" font-size="10.5" fill="#444">Air-Time (ms)</text>')
    svg.append('<rect x="135" y="252" width="12" height="10" fill="#93c5fd" rx="1"/>')
    svg.append('<text x="152" y="261" font-family="Helvetica Neue, sans-serif" font-size="10.5" fill="#222">Clean link (0% loss)</text>')
    svg.append('<rect x="275" y="252" width="12" height="10" fill="#1d4ed8" rx="1"/>')
    svg.append('<text x="292" y="261" font-family="Helvetica Neue, sans-serif" font-size="10.5" fill="#222">20% loss + BER 0.002 + Hamming FEC</text>')
    svg.append("</svg>")
    _svg_to_pdf("\n".join(svg), "fig_airtime_contested")


def fig_crossover_latency(eval_data: dict) -> None:
    bauds = eval_data["crossover"]["baud_rates"]
    xs = [i / (len(bauds) - 1) for i in range(len(bauds))]
    W, H = 560, 285
    x0, y0, pw, ph = 68, 38, 455, 190
    max_y = 14000.0
    series = [
        ("raw-utf8 (contested)", eval_data["crossover"]["contested"]["raw-utf8"]["total_e2e_ms"], "#6b7280", "5,4"),
        ("zlib-9 (contested)", eval_data["crossover"]["contested"]["zlib-9"]["total_e2e_ms"], "#2563eb", "2,2"),
        ("qwen3:1.7b E2E (enc + air)", eval_data["crossover"]["contested"]["slm:qwen3:1.7b"]["total_e2e_ms"], "#d95f02", ""),
    ]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="280" y="22" text-anchor="middle" font-family="Helvetica Neue, sans-serif" font-size="13" font-weight="700" fill="#111">Compute-vs-Bandwidth Crossover (Contested Link, N=40)</text>',
    ]
    for tick in [0, 3000, 6000, 9000, 12000]:
        y = y0 + ph - (tick / max_y) * ph
        svg.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        svg.append(f'<text x="{x0-8}" y="{y+3.5:.1f}" text-anchor="end" font-family="Helvetica Neue, sans-serif" font-size="10" fill="#555">{tick}</text>')
    svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+ph}" stroke="#222" stroke-width="1.2"/>')
    svg.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="#222" stroke-width="1.2"/>')
    for xr, b in zip(xs, bauds):
        x = x0 + xr * pw
        svg.append(f'<line x1="{x:.1f}" y1="{y0+ph}" x2="{x:.1f}" y2="{y0+ph+4}" stroke="#222" stroke-width="1"/>')
        svg.append(f'<text x="{x:.1f}" y="{y0+ph+16}" text-anchor="middle" font-family="Helvetica Neue, sans-serif" font-size="10.5" fill="#222">{b} bps</text>')
    for label, ys, col, dash in series:
        pts = [f"{x0 + xr*pw:.1f},{y0 + ph - (min(v, max_y)/max_y)*ph:.1f}" for xr, v in zip(xs, ys)]
        da = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.3"{da} points="{" ".join(pts)}"/>')
        for xr, v in zip(xs, ys):
            px, py = x0 + xr * pw, y0 + ph - (min(v, max_y) / max_y) * ph
            svg.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{col}"/>')
    svg.append('<text x="16" y="135" transform="rotate(-90 16 135)" text-anchor="middle" font-family="Helvetica Neue, sans-serif" font-size="10.5" fill="#444">Total E2E Latency (ms)</text>')
    # Legend
    lx = 68
    for label, _, col, dash in series:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<line x1="{lx}" y1="266" x2="{lx+20}" y2="266" stroke="{col}" stroke-width="2.3"{da}/>')
        svg.append(f'<text x="{lx+25}" y="270" font-family="Helvetica Neue, sans-serif" font-size="10" fill="#222">{label}</text>')
        lx += 160
    svg.append("</svg>")
    _svg_to_pdf("\n".join(svg), "fig_crossover_latency")


def main() -> None:
    eval_data = json.loads((RESULTS / "paper_eval_n40.json").read_text())
    mlx_data = json.loads((RESULTS / "mlx_full_benchmark.json").read_text())
    fig_regex_vs_slm(eval_data)
    fig_compression_ratio(eval_data, mlx_data)
    fig_airtime_contested(eval_data)
    fig_crossover_latency(eval_data)


if __name__ == "__main__":
    main()
