from multiprocessing import Pool
import zlib
import numpy as np
from arrow import *
from tables import *

N, TEMPERATURES, DROP = 10 ** 6, (1, 2, 4), 10000


def exact_error(g):
    B = blocks(g).ravel()
    f = np.zeros((2,) * 4)
    f[1, 1, 0, 0], f[0, 0, 1, 1] = 1, -1
    p, T = np.exp(g).reshape(2, 8), np.zeros((16, 16))
    for i in range(16):
        for y in (0, 1):
            T[i, 8 * y + i // 2] = p[y, i // 2]
    f = f.ravel()
    mean = B @ f
    v = np.linalg.solve(np.eye(16) - T + np.outer(np.ones(16), B), f - mean)
    return mean, (max(2 * B @ ((f - mean) * v) - B @ (f - mean) ** 2, 0) / N) ** 0.5


def job(case):
    file, k, T, g = case
    rows = []
    for kind, h in enumerate((normalise(g / T), additive_version(normalise(g / T)))):
        text = write(h, N, zlib.crc32(repr((file, k, T, kind)).encode()))          # the seed is fixed by the case
        rows.append((*exact_error(h), *count(text), *count(text[DROP:])))
    return rows


if __name__ == "__main__":
    data = {}
    for label, *_ in MODELS:
        for start in STARTS:
            name = file_name(label, 3, start)
            z = np.load(DATA / "memory3" / (name + ".npz"))
            data[name] = [tuple(map(str, p)) for p in z["pairs"]], z["logits"]
    shared = set.intersection(*[set(p) for p, _ in data.values()])
    pairs = [p for p in data[file_name("Qwen3 0.6B", 3, "with")][0] if p in shared][:20]
    print("%d pairs are shared by all models" % len(shared))
    cases = [(name, k, T, L[P.index(p)]) for name, (P, L) in data.items() for k, p in enumerate(pairs) for T in TEMPERATURES]
    with Pool(4) as pool:
        R = np.array(pool.map(job, cases, chunksize=8)).reshape(len(data), 20, 3, 2, 6)
    np.savez(RESULTS / "counting.npz", data=R, files=list(data), pairs=np.array(pairs), T=TEMPERATURES, columns=["D", "exact error", "count", "error from text", "count without first 10,000 words", "its error"])
    D, exact, c, e, c2, e2 = np.moveaxis(R, -1, 0)
    found = lambda c, e: ((abs(c) > 3 * e) & (e > 0)).sum((0, 1))
    late = (N / (N - DROP)) ** 0.5
    print("texts in which an arrow is found, of 520: from the models / from their additive versions")
    for text, f in (("error estimated from the text (used in the paper)", found(c, e)), ("exact error (first plan)", found(c, exact)),
                    ("error from the text, first 10,000 words dropped", found(c2, e2)), ("exact error, first 10,000 words dropped", found(c2, exact * late))):
        print("  %-50s %s" % (text, "   ".join("T = %d: %d / %d" % (T, *f[i]) for i, T in enumerate(TEMPERATURES))))