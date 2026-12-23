"""Draw GLP-off to GLP-on correctness transitions from Aguiar's scored pairs."""
import json
from pathlib import Path

CHAPTER = Path(__file__).resolve().parents[1]
TITLE = 'How often did correctness change with GLP on?'


def signed(value, precision=0):
    return f'{value:+.{precision}f}'.replace('-', '−')


def render(scores):
    n = scores['0']['n']
    description = [f'Muse Glimmer 1.5, {n:,} matched questions per temperature, 550 diagnostics excluded.',
                   'Rows show GLP off, columns GLP on, correct before miss on each axis.']
    body = []

    def label(x, y, text, *, bold=False, left=False):
        anchor = 'start' if left else 'middle'
        style = 'font-size="18" font-weight="700"' if bold else 'font-size="16"'
        body.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" {style}>{text}</text>')

    label(14, 123, 'GLP off', left=True, bold=True)
    label(14, 165, 'Correct', left=True)
    label(14, 216, 'Miss', left=True)
    label(14, 264, 'Changes', left=True, bold=True)
    label(14, 293, 'Δ accuracy', left=True)
    label(14, 319, '95% CI', left=True)
    for t, x in enumerate((116, 446)):
        row = scores[str(t)]
        gain, loss = row['gains'], row['losses']
        both = row['off_correct'] - loss
        neither = n - row['off_correct'] - gain
        if row['n'] != n or row['on_correct'] != both + gain or min(both, neither, gain, loss) < 0:
            raise ValueError(f'Inconsistent matched counts at T={t}')
        label(x + 150, 94, f'T = {t} · GLP on', bold=True)
        label(x + 74, 123, 'Correct')
        label(x + 226, 123, 'Miss')
        cells = (
            (x, 135, f'{both:,}', '#F6F8FA', '#D1D9E0', None),
            (x, 186, f'{gain:,} gained', '#E5F5EB', '#1A7F37', 2 * t),
            (x + 152, 135, f'{loss:,} lost', '#FCEBF1', '#B1436A', 2 * t + 1),
            (x + 152, 186, f'{neither:,}', '#F6F8FA', '#D1D9E0', None),
        )
        for cx, y, text, fill, stroke, step in cells:
            trace = '' if step is None else f' data-step="{step}"'
            body.append(f'<rect x="{cx}" y="{y}" width="148" height="47" rx="4" '
                        f'fill="{fill}" stroke="{stroke}"{trace}/>')
            label(cx + 74, y + 30, text, bold=True)
        net = gain - loss
        delta = signed(100 * net / n, 2)
        low, high = (signed(v, 2) for v in row['ci95_pp'])
        label(x + 150, 264, f'{gain + loss} flips · {signed(net)} net', bold=True)
        label(x + 150, 293, f'{delta} percentage points')
        label(x + 150, 319, f'{low} to {high} points')
        description.append(f'At T={t}, {both:,} correct in both, {neither} missed in both, '
                           f'{gain} gained and {loss} lost. Accuracy changed by {delta} percentage '
                           f'points (95% interval {low} to {high}).')
    return '\n'.join((
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 336" role="img" aria-labelledby="title desc">',
        f'<title id="title">{TITLE}</title>',
        f'<desc id="desc">{" ".join(description)}</desc>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#1F2328">',
        '<rect x="14" y="10" width="5" height="24" rx="2" fill="#0969DA"/>',
        f'<text x="30" y="31" font-size="24" font-weight="700">{TITLE}</text>',
        f'<text x="14" y="59" font-size="16" fill="#59636E">Muse Glimmer 1.5 · {n:,} matched questions per temperature · 550 diagnostics excluded</text>',
        *body, '</g>', '</svg>', '',
    ))


if __name__ == '__main__':
    scores = json.loads((CHAPTER / 'data/muse-accuracy.json').read_text(encoding='utf-8'))
    target = CHAPTER / 'figures/muse-accuracy.svg'
    target.parent.mkdir(exist_ok=True)
    target.write_text(render(scores), encoding='utf-8')
