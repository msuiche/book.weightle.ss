"""Finite scalar expert examples; no checkpoint or external dependencies."""

from fractions import Fraction as F

# Each entry is (gate, expert output norm) for a valid active token.
active = {"A": [(F(4, 5), F(1, 2))] * 9, "B": [(F(1, 2), F(4))]}
weighted_sum = {e: sum(gate * norm for gate, norm in rows) for e, rows in active.items()}
conditional_mean = {e: weighted_sum[e] / len(rows) for e, rows in active.items()}
assert weighted_sum == {"A": F(18, 5), "B": F(2)}
assert conditional_mean == {"A": F(2, 5), "B": F(2)}
assert min(weighted_sum, key=weighted_sum.__getitem__) == "B"
assert min(conditional_mean, key=conditional_mean.__getitem__) == "A"

# One separate token: the dispatcher chooses from all available experts.
router = {"A": F(6, 10), "B": F(3, 10), "C": F(1, 10)}
outputs = {"A": 2, "B": 1, "C": 8}


def weighted_output(route):
    return sum(router[e] * outputs[e] for e in route) / sum(router[e] for e in route)


stock = sorted(router, key=router.__getitem__, reverse=True)[:2]
pruned = sorted((e for e in router if e != "B"), key=router.__getitem__, reverse=True)[:2]
assert stock == ["A", "B"] and pruned == ["A", "C"]
assert weighted_output(stock) == F(5, 3)
assert weighted_output([e for e in stock if e != "B"]) == F(2)  # delete/reweight only
assert weighted_output(pruned) == F(20, 7)  # real top-2 over survivors

# Under summed gates, a static 50/50 merge of unit-basis outputs gives
# (1/2, 1/2) when the original router intended (4/5, 1/5) or (1/5, 4/5).
merged = (F(1, 2), F(1, 2))
for original in ((F(4, 5), F(1, 5)), (F(1, 5), F(4, 5))):
    assert sum((x - y)**2 for x, y in zip(merged, original)) == F(9, 50)


def quantize(block):
    """Toy symmetric grid {-scale, 0, +scale}, using exact fractions."""
    scale = max(map(abs, block))
    return tuple(scale * round(value / scale) for value in block)


block = (F(1), F(52, 100), F(49, 100))
assert quantize(block)[1:] == (F(1), F(0))
assert quantize(block[1:]) == (F(13, 25), F(13, 25))
print("Lowest weighted sum: B; lowest conditional mean: A.")
print(f"Stock top-2 output: {weighted_output(stock)}; rerouted top-2: {weighted_output(pruned)}.")
