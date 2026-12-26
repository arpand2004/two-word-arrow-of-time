import itertools
import mpmath as mp


def generator(L):
    return {c: {"A": 1 / (1 + mp.exp(-x)), "B": 1 / (1 + mp.exp(x))} for c, x in L.items()}


def stationary(p):
    C = list(p)
    n, place = len(C), {c: i for i, c in enumerate(C)}
    M, b = mp.zeros(n, n), mp.zeros(n, 1)
    for c in C:
        for y in "AB":
            M[place[c[1:] + y], place[c]] += p[c][y]
        M[place[c], place[c]] -= 1
    for j in range(n):
        M[n - 1, j] = 1
    b[n - 1] = 1
    q = mp.lu_solve(M, b)
    return {c: q[place[c]] for c in C}


def analyse(L, digits=60):
    mp.mp.dps = digits
    L = {c: mp.mpf(x) for c, x in L.items()}
    p = generator(L)
    q = stationary(p)
    P = {c + y: q[c] * p[c][y] for c in p for y in "AB"}
    K = lambda Q: mp.fsum(v * mp.log(v / Q[w[::-1]]) for w, v in Q.items())
    out = {"sigma": K(P) - K(q)}
    if len(next(iter(L))) == 3:
        out["Phi"] = (L["ABA"] - L["BBA"]) - (L["AAB"] - L["BAB"])
        out["D"] = P["AABB"] - P["BBAA"]
        out["K3"] = K(q)
    return out


def additive(h, a):
    m, s = len(a), {"A": 1, "B": -1}
    return {"".join(c): 2 * (mp.mpf(h) + mp.fsum(mp.mpf(a[k - 1]) * s[c[m - k]] for k in range(1, m + 1)))
            for c in itertools.product("AB", repeat=m)}


def loop(L, w):
    p = generator(L)
    once = lambda w: mp.fsum(mp.log(p[(w + w)[i:i + 3]][(w + w)[i + 3]]) for i in range(len(w)))
    return once(w) - once(w[::-1])