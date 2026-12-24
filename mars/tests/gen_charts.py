#!/usr/bin/env python3
"""Generate official-style benchmark SVG charts for the flash-attention family on Mars.

Data sources (no fabricated numbers):
  - cross_parsed.json          : 7-impl forward grid (fp16), [ms, TFLOPS, maxdiff, status]
  - VERSIONS_PERFORMANCE_REPORT.md : fp16 grids of the three FA3 release lines

Outputs (self-contained SVG, no external fonts):
  charts/attn_forward_vs_seqlen.svg
  charts/attn_peak_comparison.svg
  charts/fa3_versions_comparison.svg
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "charts")
os.makedirs(OUT, exist_ok=True)

SEQLENS = [512, 1024, 2048, 4096, 8192, 16384]
FONT = "Helvetica,Arial,sans-serif"

# ---------------------------------------------------------------- data ----
with open(os.path.join(HERE, "cross_parsed.json")) as f:
    CROSS = json.load(f)

IMPLS = [
    # (key, label, color, dashed)
    ("fa3_hcflash", "FA3 (HCFLASH)", "#d62728", False),
    ("fa3_vendor", "FA3 (vendor binary)", "#ff7f0e", False),
    ("fa2283", "FA2 2.8.3", "#1f77b4", False),
    ("fa2", "FA2 2.6.3", "#17becf", False),
    ("native", "Native SDPA", "#2ca02c", False),
    ("triton", "hcTriton", "#9467bd", True),
    ("tilelang", "TileLang", "#8c564b", True),
]

# fp16 grids of the three FA3 release lines, parsed from the report tables.
VER_TEXT = open(os.path.join(HERE, "VERSIONS_PERFORMANCE_REPORT.md")).read()
VER_SECTIONS = ["二、FA2-routed v3.0.0", "三、HCFLASH v3.0.0-hcflash", "四、HCFLASH v3.1.0"]


def parse_fp16_grids(section_title):
    """Return {(d, causal): [tflops x6]} from the fp16 table of a report section."""
    start = VER_TEXT.index(section_title)
    end = VER_TEXT.find("\n## ", start)
    block = VER_TEXT[start:end if end != -1 else len(VER_TEXT)]
    fp16 = block.split("### fp16", 1)[1].split("### bf16", 1)[0]
    grids = {}
    for line in fp16.splitlines():
        m = re.match(r"\|\s*(64|128)\s*\|\s*([01])\s*\|(.+)\|", line)
        if m:
            d, c = int(m.group(1)), int(m.group(2))
            vals = [float(x) for x in m.group(3).split("|")]
            grids[(d, c)] = vals
    return grids


VER_GRIDS = {
    "v3.0.0 (FA2-routed)": parse_fp16_grids(VER_SECTIONS[0]),
    "v3.0.0-hcflash": parse_fp16_grids(VER_SECTIONS[1]),
    "v3.1.0": parse_fp16_grids(VER_SECTIONS[2]),
}

# ------------------------------------------------------------ svg utils ----
def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=10, anchor="start", weight=None, fill="#000"):
    w = f' font-weight="{weight}"' if weight else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
            f'font-family="{FONT}" font-size="{size}" fill="{fill}"{w}>{esc(s)}</text>')


def line(x1, y1, x2, y2, stroke="#333", width=1, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{width}"{d}/>')


def polyline(pts, color, width=2.2, dash=None):
    p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="{width}"{d}/>'


def circles(pts, color, r=3):
    return "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}"/>' for x, y in pts)


def header(w, h):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}">\n<rect width="{w}" height="{h}" fill="#fff"/>\n')


def series_panel(x0, y0, pw, ph, ymax, ystep, title, series, xlabels,
                 dash_scale=False):
    """Draw one line-chart panel. series = [(color, dashed, [vals per_xlabel])]."""
    out = [f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#fafafa" stroke="#ddd"/>',
           text(x0 + pw / 2, y0 - 8, title, size=12, anchor="middle", weight="bold")]
    # grid + y labels
    v = 0
    while v <= ymax + 1e-9:
        y = y0 + ph - ph * v / ymax
        out.append(line(x0, y, x0 + pw, y, stroke="#e5e5e5"))
        out.append(text(x0 - 6, y + 4, f"{v:g}", size=10, anchor="end"))
        v += ystep
    # axes
    out.append(line(x0, y0, x0, y0 + ph))
    out.append(line(x0, y0 + ph, x0 + pw, y0 + ph))
    n = len(xlabels)
    xs = [x0 + pw * i / (n - 1) for i in range(n)]
    for xi, lab in zip(xs, xlabels):
        out.append(text(xi, y0 + ph + 14, lab, size=10, anchor="middle"))
    out.append(text(x0 + pw / 2, y0 + ph + 30, "sequence length", size=10, anchor="middle"))
    # series
    for color, dashed, vals in series:
        pts = [(xs[i], y0 + ph - ph * vals[i] / ymax) for i in range(n)]
        out.append(polyline(pts, color, width=2.2 if not dashed else 1.6,
                            dash="5,3" if dashed else None))
        out.append(circles(pts, color, r=3 if not dashed else 2.4))
    return out


# ------------------------------------------------- chart 1: 4-panel line ----
def chart_forward():
    W, H = 1160, 920
    parts = [header(W, H)]
    parts.append(text(W / 2, 26, "FlashAttention family on Mars GPU — attention forward speed vs sequence length",
                      size=17, anchor="middle", weight="bold"))
    parts.append(text(W / 2, 46, "fp16, hidden=2048 (heads=2048/head_dim), batch=16384/seqlen;  "
                                 "TFLOPS = 4·b·s²·heads·d / t (causal halved)",
                      size=11, anchor="middle", fill="#666"))
    # legend (horizontal)
    lx = 130
    for key, label, color, dashed in IMPLS:
        w = 10 + 6.2 * len(label)
        parts.append(line(lx, 66, lx + 22, 66, stroke=color, width=2.2 if not dashed else 1.6,
                          dash="5,3" if dashed else None))
        parts.append(text(lx + 28, 70, label, size=11))
        lx += 28 + 6.2 * len(label) + 34
    panels = [(64, 0), (64, 1), (128, 0), (128, 1)]
    pw, ph = 500, 330
    pos = [(80, 100), (630, 100), (80, 500), (630, 500)]
    for (d, c), (x0, y0) in zip(panels, pos):
        series = []
        for key, label, color, dashed in IMPLS:
            vals = [CROSS[key][f"{d}_{c}_{s}"][1] for s in SEQLENS]
            series.append((color, dashed, vals))
        title = f"head_dim={d}, causal={'True' if c else 'False'}"
        parts += series_panel(x0, y0, pw, ph, 150, 25, title, series,
                              [str(s) for s in SEQLENS])
    parts.append(text(20, H - 26, "Dashed thin lines: DSL-level reference kernels (hcTriton / TileLang), not Mars-tier tuned.",
                      size=10, fill="#666"))
    parts.append(text(20, H - 12, "FA4: N/A on Mars GPU — CuTeDSL implementation targets Hopper/Blackwell only (no runnable form).  "
                                  "Data: cross_impl_bench.py — 168/168 points OK vs fp32 SDPA reference (max|diff| ≤ 1.4e-3).  Measured on Mars GPU.",
                      size=10, fill="#666"))
    svg = "\n".join(parts) + "\n</svg>\n"
    with open(os.path.join(OUT, "attn_forward_vs_seqlen.svg"), "w") as f:
        f.write(svg)


# ------------------------------------------- chart 2: peak comparison bar ----
def chart_peak():
    W, H = 1160, 640
    parts = [header(W, H)]
    parts.append(text(W / 2, 26, "Cross-implementation peak comparison — forward TFLOPS on Mars GPU",
                      size=17, anchor="middle", weight="bold"))
    parts.append(text(W / 2, 46, "Peak = max TFLOPS over seqlen ∈ {512…16384}, fp16, hidden=2048, batch=16384/seqlen",
                      size=11, anchor="middle", fill="#666"))
    x0, y0, pw, ph = 90, 80, 1040, 430
    ymax, ystep = 160, 20
    v = 0
    while v <= ymax:
        y = y0 + ph - ph * v / ymax
        parts.append(line(x0, y, x0 + pw, y, stroke="#e5e5e5"))
        parts.append(text(x0 - 6, y + 4, f"{v}", size=10, anchor="end"))
        v += ystep
    parts.append(line(x0, y0, x0, y0 + ph))
    parts.append(line(x0, y0 + ph, x0 + pw, y0 + ph))
    parts.append(text(x0 - 55, y0 + ph / 2, "TFLOPS", size=11, anchor="middle",
                      fill="#333"))
    # rotate TFLOPS label
    parts[-1] = (f'<text x="{x0 - 55}" y="{y0 + ph / 2}" text-anchor="middle" font-family="{FONT}" '
                 f'font-size="11" fill="#333" transform="rotate(-90 {x0 - 55} {y0 + ph / 2})">TFLOPS</text>')
    groups = [(64, 0, "d=64\nnon-causal"), (64, 1, "d=64\ncausal"),
              (128, 0, "d=128\nnon-causal"), (128, 1, "d=128\ncausal")]
    slot = pw / len(groups)
    bw, gap = 30, 6
    n = len(IMPLS)
    group_w = n * bw + (n - 1) * gap
    for gi, (d, c, glabel) in enumerate(groups):
        gx = x0 + slot * gi + (slot - group_w) / 2
        for bi, (key, label, color, dashed) in enumerate(IMPLS):
            peak = max(CROSS[key][f"{d}_{c}_{s}"][1] for s in SEQLENS)
            bx = gx + bi * (bw + gap)
            bh = ph * peak / ymax
            parts.append(f'<rect x="{bx:.1f}" y="{y0 + ph - bh:.1f}" width="{bw}" '
                         f'height="{bh:.1f}" fill="{color}"' +
                         (' fill-opacity="0.75"' if dashed else "") + "/>")
            parts.append(text(bx + bw / 2, y0 + ph - bh - 5, f"{peak:.1f}", size=9,
                              anchor="middle", fill="#333"))
        # group label (two lines)
        l1, l2 = glabel.split("\n")
        cx = x0 + slot * gi + slot / 2
        parts.append(text(cx, y0 + ph + 18, l1, size=11, anchor="middle", weight="bold"))
        parts.append(text(cx, y0 + ph + 32, l2, size=10, anchor="middle", fill="#666"))
    # legend
    lx = 130
    for key, label, color, dashed in IMPLS:
        parts.append(f'<rect x="{lx}" y="{H - 66}" width="14" height="14" fill="{color}"' +
                     (' fill-opacity="0.75"' if dashed else "") + "/>")
        parts.append(text(lx + 19, H - 55, label, size=11))
        lx += 19 + 6.2 * len(label) + 24
    parts.append(text(20, H - 26, "FA3 (HCFLASH) is fastest in every panel (peak 146.2 TFLOPS, d=128 causal); "
                                  "FA3 vendor binary leads nowhere after d=64 regressions.",
                      size=10, fill="#666"))
    parts.append(text(20, H - 12, "FA4: N/A on Mars GPU — CuTeDSL implementation targets Hopper/Blackwell only.  "
                                  "Data: cross_impl_bench.py (fp16 grid, 168/168 OK).",
                      size=10, fill="#666"))
    svg = "\n".join(parts) + "\n</svg>\n"
    with open(os.path.join(OUT, "attn_peak_comparison.svg"), "w") as f:
        f.write(svg)


# --------------------------------------------- chart 3: FA3 versions line ----
def chart_versions():
    W, H = 1160, 920
    parts = [header(W, H)]
    parts.append(text(W / 2, 26, "flash-attn-3-mars release lines — forward TFLOPS vs sequence length (fp16)",
                      size=17, anchor="middle", weight="bold"))
    parts.append(text(W / 2, 46, "v3.0.0 routes to FlashAttention-2 kernels (API adapter);  "
                                 "v3.0.0-hcflash / v3.1.0 use the HCFLASH native kernel backend",
                      size=11, anchor="middle", fill="#666"))
    vseries = [
        ("v3.0.0 (FA2-routed)", "#1f77b4", False),
        ("v3.0.0-hcflash", "#d62728", False),
        ("v3.1.0", "#2ca02c", False),
    ]
    lx = 250
    for label, color, _ in vseries:
        parts.append(line(lx, 66, lx + 22, 66, stroke=color, width=2.2))
        parts.append(text(lx + 28, 70, label, size=11))
        lx += 28 + 6.6 * len(label) + 30
    panels = [(64, 0), (64, 1), (128, 0), (128, 1)]
    pw, ph = 500, 330
    pos = [(80, 100), (630, 100), (80, 500), (630, 500)]
    for (d, c), (x0, y0) in zip(panels, pos):
        series = [(color, dashed, [VER_GRIDS[name][(d, c)][i] for i in range(6)])
                  for name, color, dashed in vseries]
        title = f"head_dim={d}, causal={'True' if c else 'False'}"
        parts += series_panel(x0, y0, pw, ph, 160, 20, title, series,
                              [str(s) for s in SEQLENS])
    # annotation on d=128 non-causal panel (bottom-left, below all curves)
    ax, ay = 95, 690
    parts.append(f'<rect x="{ax}" y="{ay}" width="252" height="48" fill="#fff" '
                 f'stroke="#d62728" stroke-width="1" rx="4"/>')
    parts.append(text(ax + 10, ay + 19, "Peak 102.2 → 145.2 TFLOPS (+42%)", size=11,
                      weight="bold", fill="#d62728"))
    parts.append(text(ax + 10, ay + 36, "FA2-routed → HCFLASH native kernel", size=10, fill="#333"))
    parts.append(text(20, H - 26, "v3.0.0-hcflash and v3.1.0 share the same HCFLASH kernel; per-point differences are within measurement noise.",
                      size=10, fill="#666"))
    parts.append(text(20, H - 12, "FA4: N/A on Mars GPU — CuTeDSL implementation targets Hopper/Blackwell only.  "
                                  "Data: VERSIONS_PERFORMANCE_REPORT.md (fp16 grid, Mars GPU).",
                      size=10, fill="#666"))
    svg = "\n".join(parts) + "\n</svg>\n"
    with open(os.path.join(OUT, "fa3_versions_comparison.svg"), "w") as f:
        f.write(svg)


if __name__ == "__main__":
    chart_forward()
    chart_peak()
    chart_versions()
    # sanity: parsed version grids complete
    for name, grids in VER_GRIDS.items():
        assert len(grids) == 4, (name, grids.keys())
        for g in grids.values():
            assert len(g) == 6
    print("charts written to", OUT)
