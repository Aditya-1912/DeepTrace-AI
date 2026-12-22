"""Draw the fingerprint from independent, broken contour lines."""

import math
import random
from pathlib import Path

random.seed(22)


def ridge(r, a):
    if abs(a) < math.pi / 2:
        x = r * math.sin(a)
        y = -r * 1.03 * math.cos(a) - 10
    else:
        v = (abs(a) - math.pi / 2) / (math.pi / 2)
        x = math.copysign(r, a)
        y = -10 + v * (155 - 0.0049 * r * r)
        x -= 0.00195 * (y + 10) ** 2 * (1 - (r / 180) ** 2)
    x += 6 * math.sin(y / 32 + 0.6) + y * 0.03
    y += 0.095 * x
    return x, y


paths = []
for i in range(22):
    r = 4 + i * 5.83
    intervals = [(-3.08 + random.uniform(-0.04, 0.13), 3.05 + random.uniform(-0.08, 0.08))]
    if i % 4 != 2:
        cut = random.uniform(-2.55, 2.6)
        intervals = [(intervals[0][0], cut), (cut + 0.13, intervals[0][1])]
    for left, right in intervals:
        pts = [ridge(r, left + (right - left) * k / 179) for k in range(180)]
        path = "M" + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts[::2])
        paths.append(f'<path d="{path}"/>')
svg = (
    """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 570 380">
<defs>
<linearGradient id="ink" gradientUnits="userSpaceOnUse" x1="-90" x2="60" y1="-145" y2="141"><stop stop-color="#467eff"/><stop offset=".54" stop-color="#55eafa"/><stop offset="1" stop-color="#24dab4"/></linearGradient>
<linearGradient id="beam"><stop stop-color="#42ffe8" stop-opacity="0"/><stop offset=".5" stop-color="#cefff9"/><stop offset="1" stop-color="#42ffe8" stop-opacity="0"/></linearGradient>
<linearGradient id="lit" x2="0" y2="1"><stop stop-color="#15ffd0" stop-opacity="0"/><stop offset="1" stop-color="#15ffd0" stop-opacity=".19"/></linearGradient>
<radialGradient id="glow"><stop stop-color="#08769b" stop-opacity=".30"/><stop offset="1" stop-color="#08769b" stop-opacity="0"/></radialGradient>
<pattern id="dots" width="18" height="18" patternUnits="userSpaceOnUse"><circle cx="9" cy="9" r=".9" fill="#659bd8" opacity=".5"/></pattern>
<filter id="blur"><feGaussianBlur stdDeviation="4"/></filter>
<radialGradient id="edge"><stop offset=".55" stop-color="white"/><stop offset="1"/></radialGradient>
<mask id="mask"><ellipse cx="285" cy="190" rx="285" ry="188" fill="url(#edge)"/></mask></defs>
<ellipse cx="285" cy="190" rx="276" ry="190" fill="url(#glow)"/>
<rect width="570" height="380" fill="url(#dots)" mask="url(#mask)"/>
<g fill="none" stroke="#4483a3" stroke-width=".7">
<circle cx="285" cy="190" r="174" stroke-dasharray="2 6"/><circle cx="285" cy="190" r="183" opacity=".28"/>
<path stroke="#61ccec" stroke-width="2" d="M120 65V36H149 M421 36H450V65 M120 315V344H149 M421 344H450V315"/>
<path d="M76 125h14m-7 -7v14M481 269h14m-7 -7v14M183 357h10m-5 -5v10M480 90h12m-6 -6v12M63 253h12m-6 -6v12"/>
</g>
<g id="ridges" transform="translate(280 190) rotate(24) scale(.97)" fill="none" stroke="url(#ink)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round">"""
    + "".join(paths)
    + """</g>
<use href="#ridges" opacity=".47" filter="url(#blur)"/>
<rect x="120" y="116" width="330" height="93" fill="url(#lit)"/>
<rect x="35" y="206" width="500" height="6" fill="url(#beam)" filter="url(#blur)"/>
<rect x="35" y="208" width="500" height="1.5" fill="url(#beam)"/>
<circle cx="120" cy="209" r="3" fill="#5cffe0"/><circle cx="450" cy="209" r="3" fill="#5cffe0"/>
</svg>"""
)
(Path(__file__).resolve().parents[1] / "assets/fingerprint.svg").write_text(svg)
