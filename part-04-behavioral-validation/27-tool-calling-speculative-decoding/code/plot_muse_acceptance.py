"""Plot GLP v3 acceptance contrasts with and without the MMLU-Pro counters."""
import json
from pathlib import Path

CHAPTER = Path(__file__).resolve().parents[1]
TITLE = 'Does the gain at T = 1 survive without MMLU-Pro?'


def change(totals, omit=None):
    def rate(arm):
        accepted = totals[arm]['accepted']
        draft = totals[arm]['draft']
        if omit:
            accepted -= omit[arm]['accepted']
            draft -= omit[arm]['draft']
        if not 0 <= accepted <= draft or not draft:
            raise ValueError(f'Invalid {arm} draft counters')
        return accepted / draft

    return 100 * (rate('on') - rate('off'))


def x(points):
    return 536 + 168 * points


def render(rows):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 328" role="img" aria-labelledby="title desc">',
        f'<title id="title">{TITLE}</title>',
        '<desc id="desc">GLP v3 on minus off, in percentage points of DFlash-2 draft acceptance. At T = 0 the change is −0.80 for all tasks and −0.73 without MMLU-Pro. At T = 1 it reverses from +0.36 to −0.56. Only the full estimates have reported 95% intervals.</desc>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#1F2328" font-size="17">',
        '<rect x="14" y="10" width="5" height="24" rx="2" fill="#0969DA"/>',
        f'<text x="30" y="31" font-size="24" font-weight="700">{TITLE}</text>',
        '<text x="14" y="59" font-size="16" fill="#59636E">DFlash-2 · GLP v3 on minus off · accepted / proposed draft tokens, in percentage points</text>',
        '<g font-size="16" fill="#59636E">',
        '<text x="14" y="99">Temp.</text>',
        '<text x="92" y="99">Workload</text>',
        '<text x="298" y="99" text-anchor="end">Pairs</text>',
        '<text x="744" y="99" text-anchor="end">Δ (pp)</text>',
    ]
    for tick, label in ((-1, '−1.0'), (-0.5, '−0.5'), (0, '0'), (0.5, '+0.5')):
        color = '#59636E' if tick == 0 else '#D1D9E0'
        svg.extend((
            f'<text x="{x(tick):g}" y="99" text-anchor="middle">{label}</text>',
            f'<path d="M{x(tick):g} 110V286" stroke="{color}"/>',
        ))
    svg.extend(('</g>', '<path d="M14 198H746" stroke="#D1D9E0"/>'))
    for i, row in enumerate(rows):
        top = 133 + i * 98
        svg.append(f'<text x="14" y="{top+26}" font-weight="700">T = {row["temperature"]}</text>')
        for j, (label, omit, color) in enumerate((
            ('All 18 tasks', None, '#0969DA'),
            ('No MMLU-Pro', row['mmlu_pro'], '#72519A'),
        )):
            y = top + j * 36
            pairs = row['all']['usable_pairs']
            if omit:
                pairs -= omit['usable_pairs']
            else:
                lo, hi = map(x, row['ci95'])
                svg.append(f'<path d="M{lo:.2f} {y}H{hi:.2f}M{lo:.2f} {y-6}v12M{hi:.2f} {y-6}v12" stroke="{color}" stroke-width="2.5"/>')
            delta = change(row['all'], omit)
            value = f'{delta:+.2f}'.replace('-', '−')
            svg.extend((
                f'<text x="92" y="{y+6}">{label}</text>',
                f'<text x="298" y="{y+6}" text-anchor="end">{pairs:,}</text>',
                f'<circle cx="{x(delta):.2f}" cy="{y}" r="7" fill="{color}" data-step="{2*i+j}"/>',
                f'<text x="744" y="{y+6}" text-anchor="end" font-size="18" font-weight="700" fill="{color}">{value}</text>',
            ))
    svg.append('<text x="14" y="317" font-size="16" fill="#59636E">Whiskers: 95% paired bootstrap intervals. None reported for the 17-task subsets.</text>')
    return '\n'.join((*svg, '</g>', '</svg>')) + '\n'


if __name__ == '__main__':
    rows = json.loads((CHAPTER / 'data/muse-acceptance.json').read_text(encoding='utf-8'))
    (CHAPTER / 'figures/muse-acceptance.svg').write_text(render(rows), encoding='utf-8')
