"""Figure 15.5. Recompute the six panels from the three register experiments."""
import csv
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
INK, MUTED = '#1F2328', '#59636E'
COLORS = ('#0969DA', '#B1436A', '#1A7F37')
NAMES = ('Inkling 2 Mini', 'Nanbeige 4.2', 'Ouro 2.6B')


def load(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def measures(lane):
    if lane == 'mini':
        answers = load(DATA / 'mini-recovery.csv')
        visits = sorted(int(key[4:]) for key in answers[0] if key.startswith('gap_'))
        last = visits[-1]
        ratios = [float(r[f'to_recipient_{last}']) / float(r[f'gap_{last}']) for r in answers]
    else:
        folder = DATA / 'carry' / lane
        answers = load(folder / 'answers.csv')
        distances = [r for r in load(folder / 'distances.csv') if r['stage'] == 'sum']
        visits = sorted({int(r['visit']) for r in distances})
        ratios = [float(r['to_recipient']) / float(r['gap']) for r in distances if int(r['visit']) == visits[-1]]
        assert all(r['stock_finish'] == r['exchange_finish'] == 'stop' for r in answers)
    assert len(ratios) == len(answers) == 48
    assert len({(r['item'], r['state']) for r in answers}) == 48
    return (len(visits), sum(r['stock'] == r['target'] for r in answers),
            sum(r['exchange'] == r['target'] for r in answers),
            sum(int(r['tokens_changed']) for r in answers),
            sum(r['stock'] != r['exchange'] for r in answers), 100 * median(ratios))


def render():
    panels = zip(*(measures(key) for key in ('mini', 'nanbeige', 'ouro')))
    headings = ('Passes', 'Stock accuracy', 'Exchange accuracy', 'Changed token sequences',
                'Changed visible answers', 'Final relative displacement')
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 468" role="img" aria-labelledby="title desc">',
           '<title id="title">One row exchanged in three looped models</title>',
           '<desc id="desc">Stock and exchange accuracy agree for every model. Only Mini changes generated token sequences. All visible replies are unchanged.</desc>',
           '<g font-family="Arial, Helvetica, sans-serif">',
           f'<rect x="14" y="10" width="5" height="24" rx="2" fill="{COLORS[0]}"/>']

    def text(x, y, label, size=17, color=INK, weight='normal', anchor='start'):
        svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(label)}</text>')

    def marker(x, y, model):
        shapes = ('<circle r="6"/>', '<rect x="-6" y="-6" width="12" height="12"/>',
                  '<path d="M0 -7L7 6H-7Z"/>')
        svg.append(f'<g transform="translate({x} {y})" fill="{COLORS[model]}">{shapes[model]}</g>')

    text(30, 31, 'One row exchanged in three looped models', 24, weight='700')
    for i, name in enumerate(NAMES):
        x = 14 + i * 250
        marker(x + 7, 65, i)
        text(x + 22, 71, name, 18, weight='bold')
    track = 142
    for i, (label, limit, values) in enumerate(zip(headings, (4,48,48,48,48,100), panels, strict=True)):
        x, y = 14 + (i % 3) * 250, 112 + (i // 3) * 158
        text(x, y, label, 18, weight='bold')
        for j, (value, color) in enumerate(zip(values, COLORS)):
            cy = y + 31 + j * 34
            marker(x + 7, cy, j)
            width = track * value / limit
            svg.append(f'<rect x="{x+22}" y="{cy-7}" width="{track}" height="14" rx="3" fill="#E7EBEF" data-step="{i}"/>')
            if width:
                svg.append(f'<rect x="{x+22}" y="{cy-7}" width="{width:.3f}" height="14" rx="3" fill="{color}"/>')
            result = str(value) if i == 0 else f'{value:.2f}%' if i == 5 else f'{value}/48'
            text(x+232, cy+6, result, 17, anchor='end')
    text(14, 423, 'Rows follow the legend. Gray tracks span four passes, 48 inputs or a distance ratio of 100%.', 16, MUTED)
    text(14, 449, 'Each model uses its own clean pair gap at its last measured visit. Zero has no colored bar.', 16, MUTED)
    return '\n'.join(svg + ['</g></svg>\n'])


if __name__ == '__main__':
    (ROOT / 'figures/15-register-comparison.svg').write_text(render(), encoding='utf-8')
