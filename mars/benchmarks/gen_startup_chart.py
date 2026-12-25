# Startup first-call latency: FA2 2.8.3 base vs optimized, FA2-Mars tuned, FA2 native
W, H = 1200, 620
vals = [("FA2-Mars (2.6.3 tuned)", 2.21, "#9467bd"),
        ("FA2 native (vendor wheel)", 2.00, "#1f77b4"),
        ("FA2 2.8.3 (base, custom_op)", 570.6, "#d62728"),
        ("FA2 2.8.3 (optimized)", 1.57, "#2ca02c")]
out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
       f'<rect width="{W}" height="{H}" fill="#fff"/>',
       f'<text x="{W/2}" y="34" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="19" font-weight="bold">FA2 2.8.3 startup optimization — first attention call latency</text>',
       f'<text x="{W/2}" y="58" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="12" fill="#555">Mars GPU, fp16, B1 S512 H8 D64 causal; 570.6 ms → 1.57 ms (363×) by disabling torch.library.custom_op lazy dynamo import</text>']
x0, y0, x1, y1 = 120, 100, W-40, H-100
ymax = 600
for yv in range(0, 601, 100):
    yy = y1 - (y1-y0)*yv/ymax
    out.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="#e5e5e5"/>')
    out.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" font-family="Helvetica,Arial,sans-serif" font-size="11">{yv}</text>')
out.append(f'<text x="22" y="{(y0+y1)/2:.1f}" transform="rotate(-90 22 {(y0+y1)/2:.1f})" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="12">First call latency (ms, log scale would show small bars)</text>')
slot = (x1-x0)/len(vals); bw = slot*0.55
for i,(name,v,col) in enumerate(vals):
    cx = x0 + slot*i + slot/2
    bh = (y1-y0)*(v/ymax)
    bx = cx - bw/2
    out.append(f'<rect x="{bx:.1f}" y="{y1-bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}"/>')
    out.append(f'<text x="{cx:.1f}" y="{y1-bh-6:.1f}" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="12" font-weight="bold">{v:.2f} ms</text>')
    out.append(f'<text x="{cx:.1f}" y="{y1+22:.1f}" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11">{name}</text>')
out.append(f'<text x="{W/2}" y="{H-14}" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10.5" fill="#666">All runs in separate cold processes; import torch ≈2.1-2.2 s (shared), FA import 0.0 ms (preloaded by torch), steady call ≈0.06-0.09 ms</text>')
out.append('</svg>')
open('fa2_283_startup_opt.svg','w').write("\n".join(out))
import xml.etree.ElementTree as ET; ET.parse('fa2_283_startup_opt.svg')
