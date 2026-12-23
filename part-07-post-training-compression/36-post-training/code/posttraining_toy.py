"""Finite arithmetic examples: no model, trainer, or network access."""

from math import exp, isclose, log
from statistics import mean, pstdev

# Three mutually exclusive completions: (chosen, rejected, other).
reference = (0.40, 0.40, 0.20)
candidate = (0.30, 0.10, 0.60)
margin = log(candidate[0] / reference[0]) - log(candidate[1] / reference[1])
preference = 1 / (1 + exp(-margin))  # beta = 1
assert candidate[0] < reference[0] and isclose(preference, 0.75)
kl = sum(p * log(p / q) for p, q in zip(candidate, reference))
assert isclose(kl, 0.4342333153533426)


def clipped_term(ratio, advantage, epsilon=0.2):
    clipped = min(max(ratio, 1 - epsilon), 1 + epsilon)
    return min(ratio * advantage, clipped * advantage)


assert isclose(clipped_term(1.4, 2.0), 2.4)
assert isclose(clipped_term(0.6, -2.0), -1.6)


def group_advantages(rewards):
    center, scale = mean(rewards), pstdev(rewards)
    return tuple((reward - center) / scale if scale else 0 for reward in rewards)


assert group_advantages((1, 0, 1, 0)) == (1, -1, 1, -1)
assert group_advantages((1, 1, 1, 1)) == (0, 0, 0, 0)

# This closed toy grammar allows either an integer or an integer + " apples".
# The reward checks format alone; the independent scorer checks arithmetic.
answers = (8, 12, 4, 9)


def score(completions):
    format_reward = sum(text.isdecimal() for text in completions)
    correct = sum(int(text.split()[0]) == y for text, y in zip(completions, answers))
    return format_reward, correct


assert score(("8 apples", "12", "4 apples", "9")) == (2, 4)
assert score(("7", "12", "3", "9")) == (4, 2)
print(f"DPO preference={preference:.2f}; candidate-to-reference KL={kl:.4f} nats")
print("Format-only pass count 2 -> 4; independent correctness 4 -> 2 (4 prompts).")
