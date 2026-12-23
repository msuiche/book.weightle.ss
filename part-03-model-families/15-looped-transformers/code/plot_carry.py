"""Render the carry-model comparison using only the two distance CSVs."""
import csv
from pathlib import Path
from statistics import median, quantiles
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, BLUE, RASPBERRY = '#1F2328', '#59636E', '#0969DA', '#B1436A'


def render():
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 470" role="img" aria-labelledby="title desc">',
           '<title id="title">After the first-pass exchange</title>',
           '<desc id="desc">Distances to stock as a percentage of the clean pair gap. All 48 exchanges fall below 10 percent on every later visit. Ouro’s median rises between visits 143 and 191.</desc>',
           '<g font-family="Arial, Helvetica, sans-serif">',
           f'<rect x="14" y="10" width="5" height="24" rx="2" fill="{BLUE}"/>']

    def text(x, y, s, size=16, color=INK, bold=False, anchor='start'):
        weight = 'bold' if bold else 'normal'
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(s)}</text>')

    def line(x, x2, y, color, width):
        svg.append(f'<path d="M{x:.2f} {y}H{x2:.2f}" stroke="{color}" stroke-width="{width}"/>')

    def scale(percent):
        return 222 + percent * 42

    text(30, 31, 'After the first-pass exchange', 24, bold=True)
    text(14, 59, 'Distance from stock as a percentage of the clean pair gap at the same visit', 16, MUTED)
    for x, color, title in ((14, BLUE, 'Before RMSNorm (upper)'), (302, RASPBERRY, 'After RMSNorm (lower)')):
        line(x, x+28, 89, color, 6)
        text(x+38, 94, title, color=color, bold=True)
    text(14, 132, 'Model', 18, bold=True)
    text(166, 132, 'Visit', 18, bold=True, anchor='middle')
    text(706, 132, 'Median', 18, bold=True, anchor='middle')
    for tick in range(0, 11, 2):
        x = scale(tick)
        svg.append(f'<path d="M{x} 144V388" stroke="#D1D9E0"/>')
        text(x, 132, f'{tick}%', 16, MUTED, anchor='middle')
    y = 173
    step = 0
    for lane, model in [('nanbeige','Nanbeige 4.2'), ('ouro','Ouro 2.6B')]:
        with (ROOT / 'data/carry' / lane / 'distances.csv').open() as f:
            data = list(csv.DictReader(f))
        text(14, y+6, model, 18, bold=True)
        for visit in sorted({int(r['visit']) for r in data})[1:]:
            text(166, y+6, str(visit), 18, anchor='middle')
            for stage, offset, color in [('sum', -11, BLUE), ('normalized', 11, RASPBERRY)]:
                values = [100*float(r['ratio']) for r in data if int(r['visit']) == visit and r['stage'] == stage]
                assert len(values) == 48 and 0 <= min(values) <= max(values) <= 10
                points = [scale(v) for v in values]
                q1, center, q3 = quantiles(points, n=4, method='inclusive')
                # Leave a gap for the open median marker on any paper color.
                for left, right, width in [(min(points), max(points), 2), (q1, q3, 7)]:
                    if left < center - 5:
                        line(left, center - 5, y+offset, color, width)
                    if right > center + 5:
                        line(center + 5, right, y+offset, color, width)
                svg.append(f'<circle cx="{center:.2f}" cy="{y+offset}" r="5" fill="none" stroke="{color}" stroke-width="2.5" data-step="{step}"/>')
                text(706, y+offset+6, f'{median(values):.2f}%', 17, color, True, 'middle')
            y += 62
            step += 1
    line(14, 746, 204, '#B2BEC9', 1)
    text(14, 425, 'Thin line: full range.  Thick line: middle 50%.  Circle: median.  48 exchanges per visit.')
    text(14, 451, 'Pass 1 equals 100% by construction. The denominator changes from pass to pass.', 16, MUTED)
    return '\n'.join(svg + ['</g></svg>\n'])


if __name__ == '__main__':
    (ROOT / 'figures/15-carry-distances.svg').write_text(render(), encoding='utf-8')
