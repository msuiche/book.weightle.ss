"""Constructed prefix verification and exact two-token rejection arithmetic."""
from fractions import Fraction


def verify_greedy(proposed, target):
    for index, guess in enumerate(proposed):
        if guess != target[index]:
            return (*proposed[:index], target[index]), index
    return (*proposed, target[len(proposed)]), len(proposed)


def main():
    proposed = ('blue', 'green', 'gold')
    target = ('blue', 'red', 'gold', 'violet')
    corrected, accepted = verify_greedy(proposed, target)
    assert corrected == ('blue', 'red') and accepted == 1
    all_match, accepted = verify_greedy(proposed, (*proposed, 'violet'))
    assert all_match == ('blue', 'green', 'gold', 'violet') and accepted == 3
    p = tuple(map(Fraction, ('0.6', '0.4')))
    q = tuple(map(Fraction, ('0.8', '0.2')))
    accepted_mass = tuple(min(x, y) for x, y in zip(p, q))
    rejected = 1 - sum(accepted_mass)
    residual = tuple(max(0, x - y) / rejected for x, y in zip(p, q))
    assert accepted_mass == (Fraction(3, 5), Fraction(1, 5))
    assert rejected == Fraction(1, 5) and residual == (0, 1)
    assert tuple(m + rejected * r for m, r in zip(accepted_mass, residual)) == p
    print('Mismatch accepts 1 draft, then red. Full agreement accepts 3 drafts plus the bonus.')
    print('Accepted and corrected probability masses sum to the target, 3/5 blue and 2/5 red.')


if __name__ == '__main__':
    main()
