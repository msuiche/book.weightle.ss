"""Read two strided FP32 views from the same little-endian byte buffer."""

from struct import Struct

FLOAT32 = Struct("<f")
SHAPE = (2, 2)
OFFSET = 1  # Element units, like the strides.


def row_at(storage, row, strides):
    row_stride, column_stride = strides
    start = OFFSET + row * row_stride
    return [
        FLOAT32.unpack_from(storage, (start + col * column_stride) * FLOAT32.size)[0]
        for col in range(SHAPE[1])
    ]


if __name__ == "__main__":
    storage = b"".join(FLOAT32.pack(value) for value in (-99, 10, 20, 30, 40))
    for strides, expected in (
        ((2, 1), [[10, 20], [30, 40]]),
        ((1, 2), [[10, 30], [20, 40]]),
    ):
        rows = [row_at(storage, row, strides) for row in range(SHAPE[0])]
        assert rows == expected, (strides, rows)
        print(f"shape={SHAPE} strides={strides} offset_bytes={OFFSET * FLOAT32.size}: {rows}")
