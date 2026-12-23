"""Draw Figure 8.1 from the chapter-local tool-gate aggregates."""

import json
from pathlib import Path
from xml.sax.saxutils import escape


CHAPTER = Path(__file__).resolve().parents[1]


def render(data):
    conditions = data["conditions"]
    maximum = data["max_points"]
    pass_line = data["min_score"]
    left, right, top, bottom = 74, 746, 112, 328
    panel_width = (right - left) / len(conditions)

    def y(value):
        return bottom - (bottom - top) * value / maximum

    summary = "; ".join(
        f'{row["condition"]}: {", ".join(map(str, row["scores"]))}' for row in conditions
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 424" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">Did any 1214 repeat clear the tool-chain gate?</title>',
        f'<desc id="desc">Points out of {maximum} on each repeat. {escape(summary)}. '
        f'The pass line is {pass_line} on each repeat.</desc>',
        '<g font-family="Arial, Helvetica, sans-serif" fill="#1F2328">',
        '<rect x="14" y="10" width="5" height="24" rx="2" fill="#0969DA"/>',
        '<text x="30" y="31" font-size="24" font-weight="700">'
        'Did any 1214 repeat clear the tool-chain gate?</text>',
        '<text x="14" y="59" font-size="16" fill="#59636E">'
        f'{data["n_scenarios"]} scenarios per repeat · 2 possible points per scenario</text>',
        '<text x="14" y="90" font-size="18" font-weight="bold">Points</text>',
    ]
    for value in range(0, maximum + 1, 3):
        row_y = y(value)
        svg.extend((
            f'<path d="M{left} {row_y:g}H{right}" stroke="#D1D9E0"/>',
            f'<text x="{left-12}" y="{row_y+5:g}" text-anchor="end" '
            f'font-size="16" fill="#59636E">{value}</text>',
        ))
    for index in range(1, len(conditions)):
        x = left + panel_width * index
        svg.append(f'<path d="M{x:g} {top}V{bottom}" stroke="#D1D9E0"/>')

    pass_y = y(pass_line)
    svg.extend((
        f'<path d="M{left} {pass_y:.2f}H{right}" stroke="#72519A" data-step="0" '
        'stroke-width="2" stroke-dasharray="7 5"/>',
        f'<text x="{right-10}" y="{pass_y-9:.2f}" text-anchor="end" '
        f'font-size="16" font-weight="bold" fill="#72519A">Pass line: {pass_line}/{maximum}</text>',
    ))
    for index, condition in enumerate(conditions):
        center = left + panel_width * (index + 0.5)
        scores = condition["scores"]
        for repeat, score in enumerate(scores, start=1):
            x = center + 42 * (repeat - (len(scores) + 1) / 2)
            svg.extend((
                f'<circle cx="{x:g}" cy="{y(score):.2f}" r="6" fill="#0969DA" data-step="{index+1}"/>',
                f'<text x="{x:g}" y="{y(score)+25:.2f}" text-anchor="middle" '
                f'font-size="18" font-weight="bold">{score}</text>',
                f'<text x="{x:g}" y="351" text-anchor="middle" '
                f'font-size="16" fill="#59636E">{repeat}</text>',
            ))
        svg.append(
            f'<text x="{center:g}" y="378" text-anchor="middle" font-size="18" '
            f'font-weight="bold">{escape(condition["condition"])}</text>'
        )
    svg.extend((
        '<text x="14" y="406" font-size="16" fill="#59636E">'
        'Within each condition: repeat 1, 2, 3 from left to right</text>',
        '</g>',
        '</svg>',
    ))
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    data = json.loads((CHAPTER / "data/1214-tool-gate.json").read_text(encoding="utf-8"))
    (CHAPTER / "figures/08-1214-tool-gate.svg").write_text(render(data), encoding="utf-8")
