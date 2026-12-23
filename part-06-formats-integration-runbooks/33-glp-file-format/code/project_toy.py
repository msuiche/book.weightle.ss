#!/usr/bin/env python3
"""Reference arithmetic on invented coordinates, with no model or file I/O."""

from itertools import chain
from math import fsum


def dot(left, right):
    return fsum(x * y for x, y in zip(left, right))


def update(h, writes, reads, biases, alphas, *, relu):
    """Return the update to subtract; all rows read the same input h."""
    coefficients = []
    for read, bias, alpha in zip(reads, biases, alphas):
        centered = dot(read, h) - bias
        coefficients.append(alpha * (max(0.0, centered) if relu else centered))
    return tuple(fsum(c * v for c, v in zip(coefficients, column)) for column in zip(*writes))


def subtract(h, delta):
    return tuple(x - change for x, change in zip(h, delta))


def check(label, actual, expected):
    if actual != expected:
        raise AssertionError(f"{label}: expected {expected}, got {actual}")
    print(f"{label}: {actual}")


def main():
    v, w = (1.0, 0.0), (1.0, 0.5)

    def affine(h):
        return subtract(h, update(h, (v,), (w,), (1.5,), (1.0,), relu=True))

    edited = affine((2.0, 4.0))
    check("affine oblique", edited, (-0.5, 4.0))
    check("edited probe read", dot(w, edited), 1.5)
    check("below bias", affine((0.0, 2.0)), (0.0, 2.0))
    check("at bias", affine((0.5, 2.0)), (0.5, 2.0))

    # Each read touches the third coordinate, but neither update writes it.
    h = (2.0, 4.0, 2.0)
    writes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    reads = ((1.0, 0.0, 0.5), (0.0, 1.0, -0.5))
    delta = update(h, writes, reads, (1.5, 1.0), (1.0, 0.5), relu=True)
    check("rank two, unequal strengths", subtract(h, delta), (0.5, 3.0, 2.0))

    streams = ((3.0, 1.0), (-8.0, 2.0), (2.0, -1.0))

    def relu_delta(row, direction):
        return update(row, (direction,), (direction,), (0.0,), (1.0,), relu=True)

    single = (subtract(streams[0], relu_delta(streams[0], v)), *streams[1:])
    check("single", single, ((0.0, 1.0), (-8.0, 2.0), (2.0, -1.0)))
    mean = tuple(fsum(column) / len(streams) for column in zip(*streams))
    mean_delta = relu_delta(mean, v)
    check("mean", tuple(subtract(row, mean_delta) for row in streams), streams)
    check("per_stream", tuple(subtract(row, relu_delta(row, v)) for row in streams),
          ((0.0, 1.0), (-8.0, 2.0), (0.0, -1.0)))
    flat = tuple(chain.from_iterable(streams))
    flat_direction = (0.5, 0.0, 0.0, 0.5, 0.5, 0.5)
    edited_flat = subtract(flat, relu_delta(flat, flat_direction))
    check("concat (stream-major)", tuple(zip(edited_flat[::2], edited_flat[1::2])),
          ((1.5, 1.0), (-8.0, 0.5), (0.5, -2.5)))


if __name__ == "__main__":
    main()
