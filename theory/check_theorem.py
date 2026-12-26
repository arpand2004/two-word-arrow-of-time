from multiprocessing import Pool
import mpmath as mp
import numpy as np
from arrow import normalise, force, current, entropy_production, log_odds
from theory import second_program

N = 250000                                            
KINDS = ["any generator", "additive", "words alike"]


def run(seed):
    r, s = np.random.default_rng(seed), np.array([1.0, -1.0])
    z, y, x = s[:, None, None], s[None, :, None], s[None, None, :]         
    worst, smallest, aside = [0, 0, 0], np.inf, []
    for _ in range(N):
        width = r.uniform(0.1, 3)
        g = normalise(width * r.normal(size=(2,) * 4))
        sigma, product = entropy_production(g), force(g) * current(g)
        error = abs(sigma - product) / sigma if sigma else np.inf
        worst[0], smallest = max(worst[0], error), min(smallest, sigma)
        if error > 1e-9 or product <= 0:
            aside.append((0, g))
        a = width * r.normal(size=4)
        half = a[0] + a[1] * z + a[2] * y + a[3] * x
        sigma = abs(entropy_production(normalise(np.stack([half, -half]))))
        worst[1] = max(worst[1], sigma)
        if sigma > 1e-28:
            aside.append((1, a))
        half = width * r.normal(size=(2,) * 3)
        half = half - half[::-1, ::-1, ::-1]
        sigma = abs(entropy_production(normalise(np.stack([half, -half]))))
        worst[2] = max(worst[2], sigma)
        if sigma > 1e-28:
            aside.append((2, half))
    return worst, smallest, aside


def violation(case):
    mp.mp.dps = 60
    kind, g = case
    if kind == 1:
        L = second_program.additive(g[0], g[1:])
    else:
        table = log_odds(g) if kind == 0 else 2 * g.transpose()
        L = {"AB"[i] + "AB"[j] + "AB"[k]: float(table[i, j, k]) for i in (0, 1) for j in (0, 1) for k in (0, 1)}
    s = second_program.analyse(L)
    if kind:
        return abs(s["sigma"]) > mp.mpf(10) ** -50
    return abs(s["sigma"] - s["Phi"] * s["D"]) > mp.mpf(10) ** -30 * s["sigma"] or s["Phi"] * s["D"] <= 0


if __name__ == "__main__":
    with Pool(4) as pool:
        R = pool.map(run, range(4))
        aside = [case for r in R for case in r[2]]
        bad = pool.map(violation, aside)
    print("generators of each kind: %d" % (4 * N))
    print("any generator: largest relative difference between sigma and Phi D: %.1e, smallest sigma: %.1e" % (max(r[0][0] for r in R), min(r[1] for r in R)))
    print("additive:      largest sigma: %.1e" % max(r[0][1] for r in R))
    print("words alike:   largest sigma: %.1e" % max(r[0][2] for r in R))
    print("set aside and repeated with 60 digits: %s" % ", ".join("%s %d" % (k, sum(c[0] == i for c in aside)) for i, k in enumerate(KINDS)))
    print("violations with 60 digits: %d" % sum(bad))