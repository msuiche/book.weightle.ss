"""Compare one affine writer, its carried state, and a fixed E2M1 grid."""

from fractions import Fraction as F


MAGNITUDES = (0, F(1, 2), 1, F(3, 2), 2, 3, 4, 6)
GRID = MAGNITUDES + tuple(-x for x in MAGNITUDES[1:])


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def affine(rows, z, bias):
    return add((dot(row, z) for row in rows), bias)


def project(h, unit):
    coefficient = dot(h, unit)
    return tuple(x - coefficient * d for x, d in zip(h, unit))


def display(row):
    return f"({', '.join(map(str, row))})"


def main():
    z, bias, residual = (2, 1), (1, 0), (3, 5)
    weights = ((1, 1), (0, 2))
    horizontal = (1, 0)
    stock = affine(weights, z, bias)
    hook = project(stock, horizontal)
    edited_weights = tuple(zip(*(project(column, horizontal) for column in zip(*weights))))
    baked = affine(edited_weights, z, project(bias, horizontal))
    assert stock == (4, 2) and baked == hook == (0, 2)
    assert affine(edited_weights, z, bias) == (1, 2)
    writer_only = add(residual, hook)
    completed = project(add(residual, stock), horizontal)
    assert writer_only == (3, 7) and completed == (0, 7)
    print(f"writer stock={display(stock)} hook={display(hook)} baked={display(baked)}")
    print(f"after merge: writer only={display(writer_only)} completed projection={display(completed)}")

    unit = (F(3, 5), F(4, 5))
    column_a, column_b = (3, -2), (4, -1)
    for column in (column_a, column_b):
        target = project(column, unit)
        # No ties in this example. This is not a production format encoder.
        reloaded = tuple(min(GRID, key=lambda level: abs(level - x)) for x in target)
        assert dot(unit, target) == 0
        assert reloaded == (3, -2) and dot(unit, reloaded) == F(1, 5)
        print(f"{display(column)} -> {display(target)} -> {display(reloaded)}; leakage={dot(unit, reloaded)}")

    target = project(column_a, unit)
    zero_leakage = (2, F(-3, 2))
    nearest_error = sum((x - y) ** 2 for x, y in zip(target, column_a))
    zero_leakage_error = sum((x - y) ** 2 for x, y in zip(target, zero_leakage))
    assert dot(unit, zero_leakage) == 0
    assert (nearest_error, zero_leakage_error) == (F(1, 25), F(121, 100))
    print(f"Squared error: nearest={nearest_error}; zero leakage={zero_leakage_error}")


if __name__ == "__main__":
    main()
