"""Illustrative, one-dimensional activation rows; no inference runtime needed."""
from dataclasses import dataclass
from statistics import mean


@dataclass(frozen=True)
class Event:
    request: str
    phase: str
    positions: tuple[int, ...]
    values: tuple[int, ...]


def gather(events, lengths):
    requests = {key: {} for key in lengths}
    for event in events:
        if event.phase != "prefill":
            continue
        if event.request not in requests:
            raise ValueError("missing manifest entry")
        rows = requests[event.request]
        for position, value in zip(event.positions, event.values, strict=True):
            if not 0 <= position < lengths[event.request] or position in rows:
                raise ValueError("unexpected or duplicate position")
            rows[position] = value
    result = {}
    for key, rows in requests.items():
        if len(rows) != lengths[key]:
            raise ValueError("missing position: incomplete observation")
        result[key] = rows[lengths[key] - 1], mean(rows.values())
    return result


def main():
    events = (
        Event("worker", "warmup", (0,), (999,)),
        Event("A", "prefill", (0, 1, 2, 3), (0, 10, 20, 30)),
        Event("B", "prefill", (0, 1), (-3, 3)),
        Event("A", "prefill", (4, 5, 6), (40, 50, 60)),
        Event("A", "decode", (7,), (70,)),
    )
    lengths = {"A": 7, "B": 2}
    assert events[1].values[-1] == 30
    assert gather(events, lengths) == {"A": (60, 30), "B": (3, 0)}
    for broken, error in (
        (events[:3] + (Event("A", "prefill", (4, 6), (40, 60)), events[-1]), "missing position"),
        (events + (Event("A", "prefill", (5,), (50,)),), "duplicate position"),
    ):
        try:
            gather(broken, lengths)
        except ValueError as exc:
            assert error in str(exc)
        else:
            raise RuntimeError(error + " was accepted")
    print("First tap: A last=30. Request join: A last=60, mean=30; B last=3, mean=0.")
    print("Missing and duplicate position cases rejected.")


if __name__ == "__main__":
    main()
