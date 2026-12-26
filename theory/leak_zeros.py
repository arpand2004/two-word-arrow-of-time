import itertools
from multiprocessing import Pool
from arrow import additive_generator, entropy_production
from theory.leak_laws import three_word_coefficients, four_word_coefficients

VALUES = {5: (-2, -1, 0, 1, 2, 3), 6: (-2, -1, 0, 1, 2), 7: (-1, 0, 1, 2)}


def job(case):
    m, h, a = case
    return m, h, max(abs(entropy_production(additive_generator(h, [J * x for x in a]))) for J in (0.15, 0.3))


if __name__ == "__main__":
    cases = []
    for m, values in VALUES.items():
        for a in itertools.product(values, repeat=m):
            if a[0] == 0 or a[-1] == 0 or a < a[::-1]:      
                continue
            cases += [(m, h, a) for h, f in ((0.5, three_word_coefficients), (0, four_word_coefficients)) if not any(f(a))]
    with Pool(4) as pool:
        R = pool.map(job, cases, chunksize=50)
    for m in VALUES:
        for h in (0.5, 0):
            q = [x for a, b, x in R if (a, b) == (m, h)]
            print("m = %d, h = %.1f: %4d profiles, largest sigma %.0e" % (m, h, len(q), max(q)))
    print("total: %d profiles, sigma above 1e-20 in %d" % (len(R), sum(x > 1e-20 for _, _, x in R)))