"""Draw the four-held-taps comparison from retained counter aggregates."""
from csv import DictReader
from html import escape
from pathlib import Path

CHAPTER = Path(__file__).resolve().parents[1]
WIDTH = 260
COLS = (('structured', 156), ('prose', 462))
TITLE = 'What happened when the last auxiliary tap moved?'


def render(rows):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 352" role="img" aria-labelledby="title desc">',
        f'<title id="title">{TITLE}</title>',
        '<desc id="desc">On the same zero-to-100 percent scale, structured acceptance falls from 82.7 to 6.2 percent and prose from 25.3 to 9.4 percent when only the last shifted tap moves from 42 to 44. The stock control is also shown.</desc>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#1F2328">',
        '<rect x="14" y="10" width="5" height="24" rx="2" fill="#0969DA"/>',
        f'<text x="30" y="31" font-size="24" font-weight="700">{TITLE}</text>',
        '<text x="14" y="59" font-size="16" fill="#59636E">Accepted draft tokens ÷ proposed draft tokens · 10 prompts per class and arm</text>',
    ]
    for category, left in COLS:
        svg.append(f'<text x="{left}" y="96" font-size="18" font-weight="bold">{category.title()}</text>')
        for percent in (0, 25, 50, 75, 100):
            x = left + WIDTH * percent / 100
            label = f'{percent}%' if percent in (0, 100) else str(percent)
            svg.extend((
                f'<path d="M{x:g} 110v30m0 38v30m0 38v30" stroke="#D1D9E0"/>',
                f'<text x="{x:g}" y="333" text-anchor="middle" font-size="16" fill="#59636E">{label}</text>',
            ))
    for i, row in enumerate(rows):
        y = 115 + i * 68
        name = escape(row['configuration'])
        fill = ('#0969DA', '#B1436A', '#72519A')[i]
        svg.append(f'<text x="14" y="{y+16}" font-size="18" font-weight="bold">{name}</text>')
        for category, left in COLS:
            a = int(row[f'{category}_accepted'])
            p = int(row[f'{category}_proposed'])
            if not 0 <= a <= p or p == 0:
                raise ValueError(f'invalid draft counts for {name}/{category}')
            svg.extend((
                f'<rect x="{left}" y="{y}" width="{WIDTH * a / p:.2f}" height="20" rx="2" fill="{fill}" data-step="{i}"/>',
                f'<text x="{left}" y="{y+44}" font-size="17">{100*a/p:.1f}% · {a:,}/{p:,}</text>',
            ))
    return '\n'.join((*svg, '</g>', '</svg>')) + '\n'


if __name__ == '__main__':
    with (CHAPTER / 'data/aux-tap-acceptance.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(DictReader(stream))
    (CHAPTER / 'figures/aux-tap-acceptance.svg').write_text(render(rows), encoding='utf-8')
