"""Trace a synthetic layout row through two consumers; no model required."""

from fractions import Fraction as F


def mean(rows):
    return tuple(F(sum(column), len(rows)) for column in zip(*rows))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def remove(h, axis, strength=1):
    if strength == 0:
        return h
    coefficient = strength * F(dot(h, axis)) / dot(axis, axis)
    return tuple(x - coefficient * d for x, d in zip(h, axis))


def patch(h, donor, channel):
    return h[:channel] + (donor[channel],) + h[channel + 1:]


def consume(h, text):
    badge, indent, ink = h
    preview = "indented" if badge > 0 else "flush"
    paper = ("    " if indent > 0 else "") + text
    return preview, paper, ink


def main():
    positive = ((2, 2, 3), (2, 2, 5))
    negative = ((-2, -2, 3), (-2, -2, 5))
    axis = tuple(a - b for a, b in zip(mean(positive), mean(negative)))
    print(f"Difference of means: ({', '.join(map(str, axis))})")

    h = (2, 2, 4)
    donor = (-2, -2, 4)
    text = "Mercury rises before dawn."
    cases = (
        ("zero strength", remove(h, axis, 0), "indented", 4),
        ("remove fitted axis", remove(h, axis), "flush", 0),
        ("remove badge only", remove(h, (1, 0, 0)), "flush", 4),
        ("patch badge", patch(h, donor, 0), "flush", 4),
        ("patch indent", patch(h, donor, 1), "indented", 0),
        ("restore indent", patch(patch(h, donor, 1), h, 1), "indented", 4),
    )
    for label, row, expected_badge, expected_indent in cases:
        badge, paper, ink = consume(row, text)
        assert (badge, paper, ink) == (expected_badge, " " * expected_indent + text, 4)
        print(f"{label}: ({', '.join(map(str, row))}) -> {badge}; {paper!r}; ink={ink}")

    crossed = (2, -2, 4)
    assert remove(crossed, axis) == crossed
    assert consume(crossed, text) == ("indented", text, 4)
    print("Crossed control: fitted score is zero, preview says indented, paper is flush.")


if __name__ == "__main__":
    main()
