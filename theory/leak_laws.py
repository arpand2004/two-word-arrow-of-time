import itertools
from math import prod
import mpmath as mp


def three_word_coefficients(a):
    m = len(a)
    return [sum(a[i] * a[i + p] * a[i + p + q] - a[i] * a[i + q] * a[i + p + q] for i in range(m - p - q))
            for p in range(1, m) for q in range(p + 1, m) if p + q < m]


def four_word_coefficients(a):
    D = {}
    for w in itertools.combinations(range(len(a)), 4):
        G = (w[1] - w[0], w[2] - w[1], w[3] - w[2])
        if G != G[::-1]:
            sign = 1 if G < G[::-1] else -1
            D[min(G, G[::-1])] = D.get(min(G, G[::-1]), 0) + sign * prod(a[i] for i in w)
    return list(D.values())


def law(h, a, J):
    if h == 0:
        return 4 * J ** 8 * sum(d * d for d in four_word_coefficients(a))
    mu = mp.tanh(h)
    return 4 * mu ** 2 * (1 - mu ** 2) ** 5 * J ** 6 * sum(d * d for d in three_word_coefficients(a))