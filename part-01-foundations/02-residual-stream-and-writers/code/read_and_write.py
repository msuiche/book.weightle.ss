"""Constructed observations for residual writers and temporary reads."""
from math import exp, isclose, sqrt


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def read(streams, weights):
    return sum(x * w for x, w in zip(streams, weights))


def main():
    base, writer = (4, 1), (-1, 2)
    complete, saved = add(base, writer), base
    deferred, deferred_base = writer, base
    assert complete == add(deferred, deferred_base) == (3, 3)
    assert add(complete, saved) == (7, 4)
    print(f"Both paths deliver {complete}; adding the completed tuple yields {add(complete, saved)}")

    streams = (2, 4, 8)
    first = (0.5, 0.25, 0.75)
    second = (0, 1, 0)
    first_before = read(streams, first)
    second_before = read(streams, second)
    first_after = read(streams, (0, *first[1:]))
    second_after = read(streams, second)
    assert (first_before, first_after) == (8, 7)
    assert second_before == second_after == 4
    assert read((2, 3, 8), second) == 3
    print("First read 8→7: second reader stays at 4. Persistent edit: second reader sees 3.")

    rms = sqrt((3 * 3 + 4 * 4) / 2)
    assert tuple(round(x / rms, 4) for x in (3, 4)) == (0.8485, 1.1314)
    assert add((2 / 2, 0), (0, 4 / 2)) == (1, 2)
    assert isclose(2 / (1 + exp(-1)), 1.462, abs_tol=0.001)
    assert add((2 * 0.75, 0), (0, 4 * 0.25)) == (1.5, 1)
    assert 2 * 1 * 4 * 2 * 8 * 2 == 256


if __name__ == "__main__":
    main()
