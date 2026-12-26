from multiprocessing import Pool
import numpy as np
from arrow import entropy_production, additive_version
from tables import *


def job(key):
    _, tables = main_reading(*key[:2], memory=key[2])
    return key, np.array([entropy_production(g) for g in tables]), np.array([entropy_production(additive_version(g)) for g in tables])


if __name__ == "__main__":
    keys = [(label, start, m) for m in range(8, 3, -1) for label, *_ in MODELS for start in STARTS]
    with Pool(4) as pool:
        R = {k: (s, a) for k, s, a in pool.imap_unordered(job, keys)}
    np.savez(RESULTS / "longer_memory.npz", **{"%s|%s|%d|%s" % (*k, n): v for k in keys for n, v in zip(("model", "additive"), R[k])})
    print("pairs with sigma > sigma_add in %, memory 4 to 8")
    for label, *_ in MODELS:
        print("  %-12s %s" % (label, "   ".join("%-8s" % t + " ".join("%4.0f" % (100 * np.mean(R[label, t, m][0] > R[label, t, m][1])) for m in range(4, 9)) for t in STARTS)))
    for t in STARTS:
        print("\nall models, %s start token" % t)
        for m in range(4, 9):
            s, a = (np.concatenate([R[label, t, m][i] for label, *_ in MODELS]) for i in (0, 1))
            print("  m = %d, %d pairs: sigma > sigma_add %.0f%%   sigma_add >= sigma/10 %.0f%%   median sigma_add/sigma %.2g   largest sigma_add %.2g" % (m, len(s), 100 * np.mean(s > a), 100 * np.mean(a >= s / 10), np.median(a / s), a.max()))
    same = np.concatenate([(R[l, "with", m][0] > R[l, "with", m][1]) == (R[l, "without", m][0] > R[l, "without", m][1]) for l, *_ in MODELS for m in range(4, 9)])
    print("\nthe same answer to sigma > sigma_add with and without start token: %.0f%%" % (100 * same.mean()))