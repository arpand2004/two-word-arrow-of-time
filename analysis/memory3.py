import numpy as np
from arrow import *
from tables import *

readings = {(label, start): main_reading(label, start) for label, *_ in MODELS for start in STARTS}
Phi = {k: forces(t) for k, (_, t) in readings.items()}
sigma = {k: np.array([entropy_production(g) for g in t]) for k, (_, t) in readings.items()}
D = {k: np.array([current(g) for g in t]) for k, (_, t) in readings.items()}
limit = {label: threshold(label) for label, *_ in MODELS}
labels = [label for label, *_ in MODELS]
both = lambda f: [f(start) for start in STARTS]                 # with and without start token
resample = np.random.default_rng(1)


def sign_changes(label):
    change = (Phi[label, "with"] * Phi[label, "without"] < 0).astype(float)
    words, place = np.unique(np.array(readings[label, "with"][0]), return_inverse=True)
    place, shares = place.reshape(-1, 2), []
    for _ in range(1000):
        times = np.bincount(resample.integers(0, len(words), len(words)), minlength=len(words))
        weight = times[place[:, 0]] * times[place[:, 1]]
        shares.append((weight * change).sum() / weight.sum())
    return 100 * change.mean(), 100 * np.std(shares)


def shares(g):
    L, s = log_odds(g), np.array([1.0, -1.0])
    x, y, z = s[:, None, None], s[None, :, None], s[None, None, :]
    c = {k: (L * v).mean() ** 2 for k, v in dict(x=x, y=y, z=z, xy=x * y, xz=x * z, yz=y * z, xyz=x * y * z).items()}
    total = sum(c.values())
    return sum(v for k, v in c.items() if len(k) > 1) / total, force(g) ** 2 / 32 / total


print("TABLE 1. Qwen3 1.7B, first pair drawn:", *readings["Qwen3 1.7B", "with"][0][0])
for start in STARTS:
    g = readings["Qwen3 1.7B", start][1][0]
    print("  %-8s L(AAA ... BBB) = %s" % (start, " ".join("%.4f" % v for v in log_odds(g).ravel())))
    print("           Phi = %.5f  P(AABB) = %.6e  P(BBAA) = %.6e  D = %.4e  sigma = %.6e  Phi D = %.6e  additive version: sigma = %.0e" % (
        force(g), block_probability(g, "AABB"), block_probability(g, "BBAA"), current(g), entropy_production(g), force(g) * current(g), entropy_production(additive_version(g))))

print("\nTABLE 3 (with / without start token)")
print("%-14s %5s %14s %9s %15s %14s %21s" % ("model", "pairs", "median |Phi|", "threshold", "detected %", "sign changes %", "median sigma"))
for label in labels:
    print("%-14s %5d %6.2f / %5.2f %9.4f %6.1f / %6.1f %8.1f +- %.1f %10.1e / %.1e" % (label, len(Phi[label, "with"]), *both(lambda t: np.median(abs(Phi[label, t]))), limit[label],
        *both(lambda t: 100 * (abs(Phi[label, t]) > limit[label]).mean()), *sign_changes(label), *both(lambda t: np.median(sigma[label, t]))))
again = {t: second_reading("Pythia 2.8B", t, full=True)[1] for t in STARTS}
print("%-14s %5d %6.2f / %5.2f %9.4f %6.1f / %6.1f %8.1f %17.1e / %.1e" % ("P. 2.8B 32-bit", len(again["with"]), *both(lambda t: np.median(abs(forces(again[t])))), 0.114, *both(lambda t: 100 * (abs(forces(again[t])) > 0.114).mean()),
      100 * (forces(again["with"]) * forces(again["without"]) < 0).mean(), *both(lambda t: np.median([entropy_production(g) for g in again[t]]))))

print("\nTHEOREM: largest relative difference between sigma and Phi D in all tables: %.0e" % max((abs(sigma[k] - Phi[k] * D[k])[Phi[k] != 0] / sigma[k][Phi[k] != 0]).max() for k in Phi))
print("Additive versions: largest sigma %.0e" % max(entropy_production(additive_version(g)) for _, t in readings.values() for g in t))
print("Phi exactly zero:", {"%s, %s" % k: int((v == 0).sum()) for k, v in Phi.items() if (v == 0).any()})
zeros = [abs(forces(load(DATA / "memory3_second_library" / ("Qwen3-4B-Base_zeros%s.npz" % e))[1])) for e in STARTS.values()]
print("  the same pairs read with 32 bits: |Phi| =", " ".join("%.4f" % v for v in np.concatenate(zeros)))
same = [(np.sign(a) == np.sign(b))[abs(a) > limit[label]].all() for label in labels for t in STARTS for a, b in [(Phi[label, t][:200], forces(second_reading(label, t)[1]))]]
print("Detected cases among the first 200 pairs have the same sign in both libraries:", all(same))
print("Largest change of Phi between the two libraries: %.2f (%s)" % max((abs(Phi[label, t][:200] - forces(second_reading(label, t)[1])).max(), label) for label in labels for t in STARTS))

print("\nWHERE THE VARIATION OF L IS (medians over pairs, %, with / without start token), and median P(AAAA) + P(BBBB)")
for label in labels:
    v = both(lambda t: np.median([shares(g) for g in readings[label, t][1]], axis=0) * 100)
    repeat = both(lambda t: np.median([block_probability(g, "AAAA") + block_probability(g, "BBBB") for g in readings[label, t][1]]))
    print("  %-14s two or three words %4.1f / %4.1f   seen by Phi %4.2f / %4.2f   repetition %.5f / %.5f" % (label, v[0][0], v[1][0], v[0][1], v[1][1], *repeat))

print("\nDETECTION CRITERIA: lower share of detected pairs over the two starts, in %")
first = 10 * max(np.median(abs(forces(load(DATA / "memory3_variations" / (n + "_16" + e + ".npz"))[1]) - Phi[label, t]))
                 for label, n in (("Qwen3 0.6B", "Qwen3-0.6B-Base"), ("Qwen3 1.7B", "Qwen3-1.7B-Base"), ("Pythia 1.4B", "pythia-1.4b-deduped")) for t, e in STARTS.items())
print("  first criterion: one threshold for all models, %.2f. Corrected: ten times the error of each model; other factors for comparison" % first)
print("  %-14s %8s %s" % ("model", "first", "".join("%8s" % ("x %d" % k) for k in (3, 5, 10, 20, 30))))
for label in labels:
    low = lambda x: 100 * min(both(lambda t: (abs(Phi[label, t]) > x).mean()))
    print("  %-14s %8.1f %s" % (label, low(first), "".join("%8.1f" % low(limit[label] * k / 10) for k in (3, 5, 10, 20, 30))))