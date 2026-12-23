"""Render the paired Mini pass-end trajectories in Figure 15.4. Standard library only."""
import csv
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape

CHAPTER = Path(__file__).resolve().parents[1]
VISITS = (17, 29, 41)
INK, MUTED, BLUE, RASPBERRY = '#1F2328', '#59636E', '#0969DA', '#B1436A'


def render(rows):
    assert len(rows) == 48
    example, = [i for i, row in enumerate(rows) if row['item'] == '0' and row['state'] == 'confirmed']
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 478" role="img" aria-labelledby="title desc">',
           '<title id="title">One exchanged row, two measures of persistence</title>',
           '<desc id="desc">Every absolute displacement increases from the second pass to the third. The median ratio falls as the clean reference rows move farther apart. Item 317 exceeds twice the reference distance.</desc>',
           '<g font-family="Arial, Helvetica, sans-serif">',
           f'<rect x="14" y="10" width="5" height="24" rx="2" fill="{BLUE}"/>']

    def text(x, y, value, size=16, color=INK, anchor='start', bold=False):
        weight = 'bold' if bold else 'normal'
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}" fill="{color}">{escape(value)}</text>')

    def line(points, color, width, opacity=1, dashed=False):
        coords = ' '.join(f'{x:.2f},{y:.2f}' for x, y in points)
        dash = ' stroke-dasharray="8 4"' if dashed else ''
        svg.append(f'<polyline points="{coords}" stroke="{color}" fill="none" '
                   f'stroke-width="{width}" stroke-opacity="{opacity}" stroke-linejoin="round"{dash}/>')

    def median_dot(x, y, step=None):
        phase = '' if step is None else f' data-step="{step}"'
        svg.append(f'<circle cx="{x}" cy="{y:.2f}" r="5" fill="{BLUE}"{phase}/>')

    text(30, 31, 'One exchanged row, two measures of persistence', 24, bold=True)
    line([(14, 64), (46, 64)], MUTED, 1.5)
    text(56, 69, '48 exchanges')
    line([(206, 64), (238, 64)], RASPBERRY, 3, dashed=True)
    text(248, 69, 'Confirmed entry 317')
    line([(464, 64), (496, 64)], BLUE, 4)
    median_dot(480, 64)
    text(506, 69, 'Median at each visit')
    for panel, title, ticks in [(0, 'Distance from stock', [0, 30, 60, 90]),
                                (1, 'Distance / clean pair gap', [0, 0.5, 1, 1.5, 2, 2.5])]:
        xs = [56 + panel * 382 + j * 142 for j in range(3)]
        text(xs[0] - 42, 106, title, 18, bold=True)
        top, base = 130, 345

        def y(v):
            return base - (base-top) * v / ticks[-1]

        for tick in ticks:
            line([(xs[0], y(tick)), (xs[-1], y(tick))], '#D1D9E0', 1)
            text(xs[0]-10, y(tick)+5, f'{tick:g}', 16, MUTED, 'end')
        paths = []
        for row in rows:
            values = [float(row[f'to_recipient_{v}']) / (float(row[f'gap_{v}']) if panel else 1) for v in VISITS]
            assert all(0 <= value <= ticks[-1] for value in values)
            paths.append(values)
            line(list(zip(xs, map(y, values))), MUTED, 1.1, 0.24)
        line(zip(xs, map(y, paths[example])), RASPBERRY, 3, dashed=True)
        centers = [median(column) for column in zip(*paths)]
        line(list(zip(xs, map(y, centers))), BLUE, 4)
        for step, (x, visit, center) in enumerate(zip(xs, VISITS, centers)):
            median_dot(x, y(center), step)
            text(x, 371, f'Visit {visit}', 16, MUTED, 'middle')
            text(x, 395, f'{center:.3f}' if panel else f'{center:.2f}', 18, BLUE, 'middle', True)
    text(14, 433, 'Each line follows one final prompt position at the end of three passes through the shared core.')
    text(14, 459, 'The clean pair gap is measured again at each visit. A ratio above one is possible.', 16, MUTED)
    return '\n'.join(svg + ['</g></svg>\n'])


if __name__ == '__main__':
    with (CHAPTER / 'data/mini-recovery.csv').open() as source:
        chart = render(list(csv.DictReader(source)))
    (CHAPTER / 'figures/15-mini-recovery.svg').write_text(chart, encoding='utf-8')
