import json, math, statistics
from official_data import A100_FA2, H100_FA2, SEQS

def load(p, key):
    return {(r['D'], r['causal'], r['S']): r[key] for r in map(json.loads, open(p))}

MARS = load('fa2_mars_fwdbwd.jsonl', 'fwdbwd')
NATIVE = load('fwdbwd_fa2_native.jsonl', 'fwdbwd')
SDPA = load('fwdbwd_sdpa.jsonl', 'fwdbwd')

def bar_panel(out, x0, y0, pw, ph, D, c, series, ymax, title, fontsize=9.0):
    out.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#fff" stroke="#333" stroke-width="1.1"/>')
    out.append(f'<text x="{x0+pw/2}" y="{y0+22}" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="13" font-weight="bold">{title}</text>')
    px0, px1 = x0+56, x0+pw-14
    py0, py1 = y0+42, y0+ph-46
    for yv in range(0, int(ymax)+1, 50):
        yy = py1 - (py1-py0)*yv/ymax
        out.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px1}" y2="{yy:.1f}" stroke="#e6e6e6"/>')
        out.append(f'<text x="{px0-6}" y="{yy+4:.1f}" text-anchor="end" font-family="Helvetica,Arial,sans-serif" font-size="9.5">{yv}</text>')
    out.append(f'<text x="{x0+14}" y="{(py0+py1)/2:.1f}" transform="rotate(-90 {x0+14} {(py0+py1)/2:.1f})" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10.5">Speed (TFLOPs/s)</text>')
    slot = (px1-px0)/len(SEQS)
    bw = slot/(len(series)+1.5)
    for si, s in enumerate(SEQS):
        cx = px0 + slot*si + slot/2
        for j, (name, col, getter) in enumerate(series):
            v = getter(D, c, s)
            if v is None: continue
            bx = cx - (len(series)*bw)/2 + j*bw
            bh = (py1-py0)*v/ymax
            out.append(f'<rect x="{bx:.1f}" y="{py1-bh:.1f}" width="{bw*0.92:.1f}" height="{bh:.1f}" fill="{col}"/>')
            if v >= 20:
                out.append(f'<text x="{bx+bw*0.46:.1f}" y="{py1-bh-3:.1f}" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="{fontsize}">{v:.0f}</text>')
        out.append(f'<text x="{cx:.1f}" y="{py1+16}" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10">{s}</text>')
    out.append(f'<text x="{px0+slot*3:.1f}" y="{py1+34}" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11" font-weight="bold">Sequence length</text>')

def make_svg(series, title, subtitle, out_file, ymax=360):
    W, H = 1880, 1320
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           f'<rect width="{W}" height="{H}" fill="#fff"/>',
           f'<text x="{W/2}" y="28" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="18" font-weight="bold">{title}</text>',
           f'<text x="{W/2}" y="50" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="12" fill="#555">{subtitle}</text>']
    lx = 80
    for name, col, _ in series:
        out.append(f'<rect x="{lx}" y="66" width="14" height="14" fill="{col}"/>')
        out.append(f'<text x="{lx+20}" y="78" font-family="Helvetica,Arial,sans-serif" font-size="12">{name}</text>')
        lx += 36 + 7.0*len(name) + 25
    panels = [(64,0,'(a) Without causal mask, head dimension 64'),
              (128,0,'(b) Without causal mask, head dimension 128'),
              (64,1,'(c) With causal mask, head dimension 64'),
              (128,1,'(d) With causal mask, head dimension 128')]
    for idx, (D, c, label) in enumerate(panels):
        x0 = 40 + (idx%2)*920; y0 = 105 + (idx//2)*595
        bar_panel(out, x0, y0, 880, 540, D, c, series, ymax, label)
    out.append(f'<text x="{W/2}" y="{H-6}" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10" fill="#666">fwd+bwd FLOPs = 3.5 × forward FLOPs (bwd = 2.5×), upstream bench_sm90.py convention; fp16, hidden=2048, batch=16384/seqlen</text>')
    out.append('</svg>')
    open(out_file,'w').write("\n".join(out))
    import xml.etree.ElementTree as ET; ET.parse(out_file)

# Chart 1: FA2-Mars official-style 4-panel grouped bar chart (same layout as A100/H100 upstream Charts)
s1 = [
  ("Pytorch", "#1f77b4", lambda D,c,s: SDPA[(D,c,s)]),
  ("FA2 native", "#ff7f0e", lambda D,c,s: NATIVE[(D,c,s)]),
  ("FlashAttention-2 (Mars GPU)", "#9467bd", lambda D,c,s: MARS[(D,c,s)]),
]
make_svg(s1, "Attention forward + backward speed (Mars GPU)",
         "FA2-Mars tuned vs FA2 native (vendor wheel) and Pytorch SDPA — same layout as upstream A100/H100 charts",
         "fa2_mars_fwd_bwd_benchmark.svg", ymax=150)

# Chart 2: FA2-Mars vs A100 vs H100 (official FA2 numbers)
s2 = [
  ("A100 80GB SXM4 (official FA2)", "#1f77b4", lambda D,c,s: A100_FA2[(D,c)][SEQS.index(s)]),
  ("H100 80GB SXM5 (official FA2)", "#ff7f0e", lambda D,c,s: H100_FA2[(D,c)][SEQS.index(s)]),
  ("FA2-Mars (this repo)", "#9467bd", lambda D,c,s: MARS[(D,c,s)]),
]
make_svg(s2, "FA2-Mars vs A100 / H100 — attention forward + backward speed",
         "Official upstream FlashAttention-2 bars on A100 80GB SXM4 / H100 80GB SXM5 vs FA2-Mars real-card measurements (fp16)",
         "fa2_mars_vs_a100_h100.svg", ymax=360)

