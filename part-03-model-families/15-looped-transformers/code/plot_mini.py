"""Draw Figure 15.2 from mini_geometry.py's six within-visit comparisons."""
import csv
from pathlib import Path
from xml.sax.saxutils import escape

CHAPTER = Path(__file__).resolve().parents[1]
INK, MUTED, BLUE, RASPBERRY = '#1F2328', '#59636E', '#0969DA', '#B1436A'


def main():
    with (CHAPTER / 'data/mini-summary.csv').open() as stream:
        rows = [r for r in csv.DictReader(stream) if r['fit_visit'] == r['test_visit']]
    assert len(rows) == 6
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 524" role="img" aria-labelledby="title desc">',
           '<title id="title">Inkling 2 Mini: two gates, one orthogonal edit</title>',
           '<desc id="desc">Percent of paired squared error removed. Final-token edits increase error on the first visit. Pooled scores overlap on visits 20 and 32.</desc>',
           '<g font-family="Arial, Helvetica, sans-serif" fill="#1F2328">',
           f'<rect x="14" y="10" width="5" height="24" rx="2" fill="{BLUE}"/>']

    def text(x, y, label, size=16, color=INK, anchor='start', weight='normal'):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{escape(label)}</text>')

    text(30, 31, 'Two gates, one orthogonal edit', 24, weight='700')
    text(14, 59, 'Inkling 2 Mini · 32 held-out pairs · physical layer 8 · fit and test at the same visit', 16, MUTED)
    text(14, 96, 'Row', 18, weight='bold')
    text(109, 96, 'Visit', 18, anchor='middle', weight='bold')
    text(345, 96, 'Paired squared error removed (%)', 18, anchor='middle', weight='bold')
    arms = [('same_gate', -7, BLUE, 586, 'Same'), ('separate_gate', 7, RASPBERRY, 695, 'Separate')]
    for _, _, color, column, label in arms:
        text(column, 96, label, 18, color, 'middle', 'bold')

    def scale(score):
        return 320 + 2 * score

    for tick in (-75, -50, -25, 0, 25, 50, 75, 100):
        x = scale(tick)
        color = MUTED if tick == 0 else '#D1D9E0'
        svg.append(f'<path d="M{x} 136V446" stroke="{color}" stroke-width="{2 if tick == 0 else 1}"/>')
        text(x, 124, str(tick).replace('-', '−'), 16, MUTED, 'middle')
    for i, row in enumerate(rows):
        y = 160 + 50 * i + (12 if i >= 3 else 0)
        if i == 3:
            svg.append('<path d="M14 291H746" stroke="#B2BEC9"/>')
        if i % 3 == 0:
            text(14, y + 6, {'last': 'Final', 'mean': 'Mean'}[row['pool']], 18, weight='bold')
        text(109, y + 6, row['test_visit'], 18, anchor='middle')
        for arm, offset, color, column, _ in arms:
            value = float(row[arm])
            x, cy = scale(value), y + offset
            svg.append(f'<path d="M{scale(0)} {cy}H{x:.2f}" stroke="{color}" stroke-width="8" data-step="{i}"/>')
            text(column, y + 6, f'{value:.2f}'.replace('-', '−'), 18, color, 'middle', 'bold')
    text(14, 479, 'Upper bar: same-axis gate.   Lower bar: separate read.   Zero: leave both rows unchanged.')
    text(14, 505, 'Negative scores mean more error. The target is the paired none row, not a generated answer.', 16, MUTED)
    svg.append('</g></svg>')
    (CHAPTER / 'figures/15-mini-gates.svg').write_text('\n'.join(svg) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
