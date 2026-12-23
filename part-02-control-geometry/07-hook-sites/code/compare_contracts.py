"""Synthetic tests of two hook orderings; no runtime adapter is installed."""
from math import isclose, sqrt
from struct import pack, unpack


def plus(a, b):
    return tuple(x + y for x, y in zip(a, b))


def minus(a, b):
    return tuple(x - y for x, y in zip(a, b))


def zero_first(row):
    return 0, row[1]


def rms(row):
    divisor = sqrt(sum(x * x for x in row) / len(row))
    return tuple(x / divisor for x in row)


def bf16(value):
    bits, = unpack(">I", pack(">f", value))
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return unpack(">f", pack(">I", rounded))[0]


def main():
    base, desired = (4, 1), (3, 3)
    pending = minus(desired, base)
    assert plus(base, pending) == desired
    assert plus(base, desired) == (7, 4)
    assert plus(desired, pending) == (2, 5)
    before = rms(zero_first((3, 4)))
    after = zero_first(rms((3, 4)))
    assert before[0] == after[0] == 0
    assert isclose(before[1], sqrt(2)) and isclose(after[1], 4 / sqrt(12.5))
    assert before != after
    assert bf16(bf16(256 + 1) - 256) == 0 and bf16(1) == 1
    print(f"Deferred writer {pending}; next complete row {desired}.")
    print(f"RMSNorm after zeroing {before}; RMSNorm before zeroing {after}.")
    print("Constructed BF16 add/subtract round-trip returns 0 for writer 1.")


if __name__ == "__main__":
    main()
