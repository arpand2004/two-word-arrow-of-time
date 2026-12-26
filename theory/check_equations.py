import itertools
import mpmath as mp
import numpy as np
from arrow import *
from theory import second_program as sp
from theory.leak_laws import law

r, s = np.random.default_rng(5), np.array([1.0, -1.0])
random_generator = lambda m=3: normalise(2 * r.normal(size=(2,) * (m + 1)))
relative = lambda a, b: abs(a - b) / abs(b)


def worst(text, f, n=200):
    print("%-72s %.0e" % (text, max(f() for _ in range(n))))


def ring():
    g = random_generator()
    P = lambda w: block_probability(g, w)
    D = [P(w) - P(w[::-1]) for w in ("AABB", "BBAB", "BABA", "ABAA")]
    return max(max(abs(d - D[0]) for d in D), abs(P("AAAB") - P("BAAA")), abs(P("ABBB") - P("BBBA")))


def three():
    P = stationary(random_generator())
    return abs(P - P.transpose()).max()


def eq10():
    g = random_generator()
    L = log_odds(g)
    xy, xz = (L * s[:, None, None] * s[None, :, None]).mean(), (L * s[:, None, None] * s[None, None, :]).mean()
    return abs(force(g) - 4 * (xz - xy))


def renamed():
    g = random_generator()
    h = g[::-1, ::-1, ::-1, ::-1]
    return max(abs(force(g) + force(h)), abs(current(g) + current(h)), relative(entropy_production(h), entropy_production(g)))


def temperature():
    g, T = random_generator(), r.uniform(0.3, 5)
    return abs(force(normalise(g / T)) - force(g) / T)


def loops():
    g = log_odds(random_generator())
    L = {a + b + c: float(g["AB".index(a), "AB".index(b), "AB".index(c)]) for a, b, c in itertools.product("AB", repeat=3)}
    Phi = (L["ABA"] - L["BBA"]) - (L["AAB"] - L["BAB"])
    return float(max(abs(sp.loop(L, "AABBAB") - Phi), abs(sp.loop(L, "AABABB") + Phi)))


def eq13():
    m = int(r.integers(1, 7))
    h, a = r.normal(), r.normal(size=m) * 0.7
    g = additive_generator(h, a)
    V = (g[0] + g[1]) / 2                             # ln P(A) + ln P(B) = 2 V
    return abs((stationary(g) * (V - V.transpose())).sum() - entropy_production(g))


def m4_equal():
    a = r.normal(size=4)
    a[2] = a[1]
    return abs(entropy_production(additive_generator(r.normal(), a)))


def palindrome():
    a = r.normal(size=int(r.integers(4, 8)))
    return abs(entropy_production(additive_generator(r.normal(), a + a[::-1])))


worst("Eq. (5)   current equal on all four links; no asymmetry elsewhere", ring)
worst("Eq. (6)   blocks of three are symmetric", three)
worst("Eq. (9)   sigma = Phi D, relative difference", lambda: (lambda g: relative(force(g) * current(g), entropy_production(g)))(random_generator()))
worst("Sec. 3.2  one turn of the loop AABBAB produces Phi, AABABB minus Phi", loops, 20)
worst("Sec. 3.3  temperature: Phi(T) = Phi/T", temperature)
worst("Eq. (10)  Phi = 4 (beta_xz - beta_xy)", eq10)
worst("Sec. 3.3  exchanging the names A and B: Phi, D change sign, sigma does not", renamed)
worst("Sec. 3.3  memory two: sigma", lambda: abs(entropy_production(random_generator(2))))
worst("Eq. (13)  sigma from the normalization V, memory 1 to 6", eq13)
worst("Sec. 4    memory four without preference: sigma", lambda: abs(entropy_production(additive_generator(0, r.normal(size=4)))))
worst("Sec. 4    memory four with a_2 = a_3: sigma", m4_equal)
worst("Sec. 4    mirror-symmetric profile, memory 4 to 7: sigma", palindrome)

print("\nLeak laws: exact sigma (90 digits) divided by the law, at J = 0.0001")
mp.mp.dps = 90
J = mp.mpf(10) ** -4
for m, h in ((4, 0.5), (5, 0.5), (5, 0), (6, 0.5), (6, 0)):
    a = [float(x) for x in r.normal(size=m)]
    exact = sp.analyse(sp.additive(h, [J * mp.mpf(x) for x in a]), 90)["sigma"]
    print("  m = %d, h = %.1f: %s" % (m, h, mp.nstr(exact / law(h, a, J), 8)))

print("\nAppendix C: generators that add probabilities")
x, y, z = s[:, None, None], s[None, :, None], s[None, None, :]
for text, p in (("0.3 + 0.1 s_x + 0.15 s_y + 0.02 s_z", 0.3 + 0.1 * x + 0.15 * y + 0.02 * z), ("1/2 + (s_x + s_z)/8", 0.5 + (x + z) / 8 + 0 * y)):
    print("  P(A) = %-36s Phi = %.2f" % (text, force(np.log(np.stack([p, 1 - p])).transpose(0, 3, 2, 1))))
