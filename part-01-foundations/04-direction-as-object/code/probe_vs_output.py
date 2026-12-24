"""Figure 4.2: distinguish predicting a token from controlling its logit margin."""

from fractions import Fraction


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def mean(rows):
    return tuple(Fraction(sum(col), len(rows)) for col in zip(*rows, strict=True))


def remove(row, axis):
    # Using the squared length avoids rounding a normalized diagonal.
    scale = Fraction(dot(row, axis), dot(axis, axis))
    return tuple(x - scale * d for x, d in zip(row, axis, strict=True))


def patch(row, donor, index):
    return row[:index] + (donor[index],) + row[index + 1:]


def observe(row):
    probe = 'yes' if row[0] > 0 else 'no'
    yes = dot(row, (0, 1, 1))
    no = dot(row, (0, -1, 1))
    winner = 'tie' if yes == no else ('yes' if yes > no else 'no')
    return probe, yes, no, winner


def main():
    yes_rows = ((2, 2, 3), (2, 2, 5))
    no_rows = ((-2, -2, 3), (-2, -2, 5))
    for row in yes_rows + no_rows:
        probe, _, _, winner = observe(row)
        assert probe == winner
    axis = tuple(a - b for a, b in zip(mean(yes_rows), mean(no_rows), strict=True))
    assert axis == (4, 4, 0)

    live = (2, 2, 4)
    donor = (-2, -2, 4)
    crossed = patch(live, donor, 1)
    cases = (
        ('original', live, ('yes', 6, 2, 'yes')),
        ('copy x', patch(live, donor, 0), ('no', 6, 2, 'yes')),
        ('copy y', crossed, ('yes', 2, 6, 'no')),
        ('remove axis', remove(live, axis), ('no', 4, 4, 'tie')),
        ('restore y', patch(crossed, live, 1), ('yes', 6, 2, 'yes')),
        ('remove axis after copying y', remove(crossed, axis), ('yes', 2, 6, 'no')),
    )
    assert remove(crossed, axis) == crossed
    for label, row, expected in cases:
        result = observe(row)
        assert result == expected, (label, result)
        probe, yes, no, winner = result
        coordinates = ', '.join(map(str, row))
        print(f'{label}: ({coordinates})  probe={probe}  logits=({yes}, {no})  model={winner}')


if __name__ == '__main__':
    main()
