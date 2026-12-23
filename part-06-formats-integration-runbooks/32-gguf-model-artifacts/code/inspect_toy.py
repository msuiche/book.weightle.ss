#!/usr/bin/env python3
"""Build and inspect an in-memory TAB0 fixture (not GGUF)."""

import argparse
import struct


ALIGNMENT_KEY = b"general.alignment"


def align_up(position, alignment):
    return position + (-position % alignment)


def encoded_string(value):
    return struct.pack("<Q", len(value)) + value


def fixture(alignment):
    def descriptor(name, count, offset):
        return encoded_string(name) + struct.pack("<IQIQ", 1, count, 0, offset)

    prefix = struct.pack("<4sIQQ", b"TAB0", 1, 2, 1)
    metadata = encoded_string(ALIGNMENT_KEY) + struct.pack("<II", 4, alignment)
    directory = descriptor(b"signal", 2, 0) + descriptor(b"bias", 1, alignment)
    header = prefix + metadata + directory
    padding = b"\x00" * (-len(header) % alignment)
    signal = struct.pack("<ff", 1.5, -2.0)
    bias = struct.pack("<f", 0.25)
    return header + padding + signal + b"\x00" * (alignment - len(signal)) + bias


def inspect(data):
    magic, version, tensor_count, metadata_count = struct.unpack_from("<4sIQQ", data)
    if (magic, version, tensor_count, metadata_count) != (b"TAB0", 1, 2, 1):
        raise ValueError("expected the TAB0 exercise fixture")
    cursor = 24

    def read_string():
        nonlocal cursor
        (length,) = struct.unpack_from("<Q", data, cursor)
        cursor += 8
        if length > len(data) - cursor:
            raise ValueError("truncated string")
        start = cursor
        cursor += length
        return data[start:cursor]

    key = read_string()
    tag, alignment = struct.unpack_from("<II", data, cursor)
    if (key, tag) != (ALIGNMENT_KEY, 4) or alignment not in (32, 64):
        raise ValueError("expected a supported TAB0 alignment record")
    cursor += 8
    metadata_end = cursor

    descriptors = []
    for _ in range(tensor_count):
        name = read_string().decode("ascii")
        (rank,) = struct.unpack_from("<I", data, cursor)
        if rank != 1:
            raise ValueError("TAB0 requires a one-dimensional array")
        count, dtype, relative = struct.unpack_from("<QIQ", data, cursor + 4)
        cursor += 24
        if dtype != 0 or relative % alignment:
            raise ValueError("TAB0 requires aligned F32 arrays")
        descriptors.append((name, count, relative))

    base = align_up(cursor, alignment)
    print(f"metadata_end={metadata_end}, descriptor_end={cursor}, base={base}")
    previous_end = base
    for name, count, relative in descriptors:
        start = base + relative
        end = start + count * 4
        if start < previous_end or end > len(data):
            raise ValueError("overlapping or truncated tensor data")
        values = struct.unpack_from(f"<{count}f", data, start)
        print(f"{name}: relative={relative}, file=[{start},{end}), values={values}")
        previous_end = end


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment", type=int, choices=(32, 64), default=64)
    inspect(fixture(parser.parse_args().alignment))
