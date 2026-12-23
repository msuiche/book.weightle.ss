"""Plot the change in pooled rates for Aguiar's natural 32-slot queue."""
import json
from pathlib import Path

CHAPTER = Path(__file__).resolve().parents[1]
TITLE = 'Why did requests/min fall more than tokens/s?'
ZERO = 486
PX_PER_PERCENT = 29


def rates(arm):
    tokens, requests, seconds = arm['generated'], arm['n'], arm['block_seconds']
    return tokens / seconds, tokens / requests, 60 * requests / seconds


def render(data):
    off, on = data['off'], data['on']
    if off['n'] != on['n']:
        raise ValueError('The queue comparison requires equal request counts')
    subtitle = f'GLP v3 off → on · 32 slots · {off["n"]:,} requests per arm · 18 workloads · T = 0 and 1 interleaved'
    labels = ('Generated tokens/s', 'Generated tokens/reply', 'Requests/min')
    description = [subtitle]
    plot = []
    for tick in range(-8, 9, 4):
        x = ZERO + tick * PX_PER_PERCENT
        label = f'{tick:+d}%'.replace('-', '−') if tick else '0%'
        plot.extend((
            f'<path d="M{x} 255v7" stroke="#59636E"/>',
            f'<text x="{x}" y="282" text-anchor="middle" font-size="16" fill="#59636E">{label}</text>',
        ))
    plot.append(f'<path d="M{ZERO} 77V255" stroke="#59636E" stroke-width="1.5"/>')
    for i, (name, before, after) in enumerate(zip(labels, rates(off), rates(on))):
        change = 100 * (after / before - 1)
        delta = f'{change:+.2f}%'.replace('-', '−')
        description.append(f'{name}: {before:,.2f} to {after:,.2f} ({delta})')
        y = 104 + i * 61
        end = ZERO + PX_PER_PERCENT * change
        color = ('#0969DA', '#72519A', '#0969DA')[i]
        offset, anchor = (10, 'start') if change > 0 else (-10, 'end')
        plot.extend((
            f'<text x="14" y="{y-2}" font-size="18" font-weight="bold">{name}</text>',
            f'<text x="14" y="{y+19}" font-size="17">{before:,.2f} → {after:,.2f}</text>',
            f'<rect x="{min(ZERO, end):.2f}" y="{y-11}" width="{abs(end-ZERO):.2f}" height="22" rx="2" fill="{color}" data-step="{i}"/>',
            f'<text x="{end+offset:.2f}" y="{y+6}" text-anchor="{anchor}" font-size="18" font-weight="bold">{delta}</text>',
        ))
    return '\n'.join((
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 298" role="img" aria-labelledby="title desc">',
        f'<title id="title">{TITLE}</title>',
        f'<desc id="desc">{". ".join(description)}.</desc>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#1F2328">',
        '<rect x="14" y="10" width="5" height="24" rx="2" fill="#0969DA"/>',
        f'<text x="30" y="31" font-size="24" font-weight="700">{TITLE}</text>',
        f'<text x="14" y="59" font-size="16" fill="#59636E">{subtitle}</text>',
        *plot,
        '<text x="14" y="282" font-size="16" fill="#59636E">Change from GLP off</text>',
        '</g>', '</svg>', '',
    ))


if __name__ == '__main__':
    data = json.loads((CHAPTER / 'data/muse-throughput.json').read_text(encoding='utf-8'))
    (CHAPTER / 'figures/muse-throughput.svg').write_text(render(data), encoding='utf-8')
