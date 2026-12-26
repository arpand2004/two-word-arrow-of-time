from multiprocessing import Pool
import mpmath as mp
import numpy as np
from tables import DATA
from theory import second_program
from theory.leak_laws import law

z = dict(np.load(DATA / "leak.npz"))
J, H = z["J"], z["h"]


def again(case):
    mp.mp.dps = 90
    m, h, j, i = case
    stored = float(z["sigma%d" % m][h, j, i])
    a = [mp.mpf(float(J[j])) * mp.mpf(float(x)) for x in z["a%d" % m][i]]
    exact = second_program.analyse(second_program.additive(H[h], a), 90)["sigma"]
    return float(abs(exact)) if m == 4 and h == 0 else 0, 0 if m == 4 and h == 0 else float(abs(stored / exact - 1))


if __name__ == "__main__":
    for h in (1, 0):
        print("\nh = %.1f, law J^%d" % (H[h], 6 if h else 8))
        for m in range(4, 9):
            a, sigma = z["a%d" % m], z["sigma%d" % m][h]
            if m == 4 and h == 0:
                print("  m = 4: largest sigma %.0e" % abs(sigma).max())
                continue
            c = np.array([float(law(H[h], [float(x) for x in p], 1)) for p in a])
            ratio = sigma / (c * J[:, None] ** (6 if h else 8))
            power = np.median(np.log(sigma[1] / sigma[0])) / np.log(J[1] / J[0])
            near = abs(J - 0.058).argmin()
            print("  m = %d, %4d profiles: median sigma/law %.4f at J = 0.01 and %.3f at J = %.3f; median power %.3f; largest sigma %.2f" % (m, len(a), np.median(ratio[0]), np.median(ratio[near]), J[near], power, sigma.max()))
    cases = [(m, h, j, i) for m in (8, 7, 6, 5, 4) for h in (0, 1) for j in (0, 7, 15) for i in range({7: 2, 8: 1}.get(m, 5))]
    with Pool(4) as pool:
        R = pool.map(again, cases, chunksize=1)
    print("\n%d values again with 90 digits: largest relative difference %.0e; m = 4, h = 0: sigma below %.0e" % (len(R), max(r[1] for r in R), max(r[0] for r in R)))