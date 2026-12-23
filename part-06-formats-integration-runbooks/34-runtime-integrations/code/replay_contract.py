"""Paper traces for Chapter 34. Python references, no model or GPU required."""


def replay_trace():
    original = [0.0]
    host = original

    def read_host():
        return host[0]

    def read_captured(buffer=host):
        return buffer[0]

    def read_constant(value=host[0]):
        return value

    def observe():
        return tuple(2 * (3 - read() * 3) for read in (read_host, read_captured, read_constant))

    yield 'capture', observe()
    original[0] = 0.5
    yield 'write A', observe()
    host = [0.25]
    yield 'rebind B', observe()
    original[0] = 0.0
    yield 'reset A', observe()


def pack(rows, source_indices):
    return [rows[i] for i in source_indices]


def compress(values, completed=(), pending=None):
    """Return fresh pair means plus the incomplete pair, if any."""
    rows = list(completed)
    for value in values:
        if pending is None:
            pending = value
        else:
            rows.append((pending + value) / 2)
            pending = None
    return rows, pending


def main():
    observations = list(replay_trace())
    assert [result for _, result in observations] == [
        (6, 6, 6), (3, 3, 6), (4.5, 3, 6), (4.5, 6, 6)
    ]
    print('step: host, captured address, frozen value')
    for step, result in observations:
        print(f'{step}: {result}')

    for owners, indices in [('AAAB', [3, 1]), ('BAAA', [0, 2])]:
        marks = [int(owner == 'B') for owner in owners]
        selected = pack(marks, indices)
        assert pack(owners, indices) == ['B', 'A'] and selected == [1, 0]
        print(f'{owners} -> BA: gathered {selected}, stale prefix {marks[:2]}')

    values = (2, 6, 8, 12)
    cold = compress(values)
    assert cold == ([4, 10], None)
    for split in (2, 3):
        saved, partial = compress(values[:split])
        restored = compress(values[split:], saved, partial)
        missing = compress(values[split:], saved)
        assert restored == cold
        assert missing == (cold if split == 2 else ([4], 12))
        print(f'after {split}: restored {restored}, rows alone {missing}')


if __name__ == '__main__':
    main()
