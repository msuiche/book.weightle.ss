"""One illustrative causal attention head; no checkpoint or dependencies."""
from math import exp, isclose, sqrt

EMBED = {7: (0, 0, 1, 0), 2: (0, 1, 2, 0), 9: (0, 2, 3, 0), 6: (1, 1, 0, 0)}
HEAD_IDS = (2, 6, 7, 9)


def forward(ids, cache):
    for token in ids:
        q, k, v, unused = EMBED[token]
        cache.append((k, v))
        scores = [q * key for key, _ in cache]
        offset = max(scores)
        weights = [exp(score - offset) for score in scores]
        read = sum(w * value for w, (_, value) in zip(weights, cache)) / sum(weights)
        row = (q + read, k, v, unused)
    scale = sqrt(sum(channel * channel for channel in row) / len(row) + 1e-5)
    a, b, c, _ = row
    return tuple(ch / scale for ch in (a, c, -a, b))


def greedy(logits):
    return max(zip(HEAD_IDS, logits), key=lambda item: item[1])[0]


def main():
    prompt = [7, 2, 9]
    cache = []
    prefill = forward(prompt, cache)
    assert cache == [(0, 1), (1, 2), (2, 3)]
    first = greedy(prefill)
    assert first == 6
    print(f"Prefill positions 0–2: {prefill}, selected {first}")
    cached = forward([first], cache)
    replay = forward([*prompt, first], [])
    lost = forward([first], [])
    assert cache == [(0, 1), (1, 2), (2, 3), (1, 0)]
    assert all(isclose(a, b, abs_tol=1e-12) for a, b in zip(cached, replay))
    assert greedy(cached) == greedy(lost) == 2 and cached != lost
    print(f"Position 3 (cached): {cached}, selected {greedy(cached)}")
    print(f"Positions 0–3 (replay): {replay}, selected {greedy(replay)}")
    print(f"Lost prefix (wrong): {lost}, selected {greedy(lost)}")


if __name__ == "__main__":
    main()
