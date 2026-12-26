import numpy as np


def normalise(f):
    f = f - f.max(0)
    return f - np.log(np.exp(f).sum(0))


def log_odds(logp):
    return (logp[0] - logp[1]).transpose()


def force(logp):
    L, A, B = log_odds(logp), 0, 1
    return (L[A, B, A] - L[B, B, A]) - (L[A, A, B] - L[B, A, B])


def stationary(logp):
    K, m = logp.shape[0], logp.ndim - 1
    n = K ** m
    P, p, x = np.zeros((n, n)), np.exp(logp).reshape(K, n), np.arange(n)
    for y in range(K):
        P[x, y * K ** (m - 1) + x // K] += p[y]
    for k in range(n - 1, 0, -1):
        P[:k, k] /= P[k, :k].sum()
        P[:k, :k] += np.outer(P[:k, k], P[k, :k])
    q = np.ones(n)
    for k in range(1, n):
        q[k] = q[:k] @ P[:k, k]
        if q[k] > 1e200:
            q[:k + 1] /= q[k]
    return (q / q.sum()).reshape((K,) * m)


def blocks(logp):
    return np.exp(logp) * stationary(logp)


def block_probability(logp, word):
    return blocks(logp)[tuple("AB".index(c) for c in reversed(word))]


def current(logp):
    B = blocks(logp)
    return B[1, 1, 0, 0] - B[0, 0, 1, 1]


def entropy_production(logp):
    def K(P):
        mirror = P.transpose()
        r = (P - mirror) / mirror
        small = np.abs(r) < 0.1                      
        r = np.where(small, r, 0)
        return np.where(small, mirror * ((1 + r) * np.log1p(r) - r), P * np.log(P / mirror) - P + mirror).sum()
    P = blocks(logp)
    return K(P) - K(P.sum(0))


def additive_version(logp):
    m, s = logp.ndim - 1, np.array([1.0, -1.0])
    g = (logp[0] - logp[1]) / 2
    out = np.full(g.shape, g.mean())
    for k in range(m):
        sk = s.reshape([2 if i == k else 1 for i in range(m)])
        out = out + (g * sk).mean() * sk
    return normalise(np.stack([out, -out]))


def additive_generator(h, a):
    m, g = len(a), float(h)
    for k in range(m):
        g = g + a[k] * np.array([1.0, -1.0]).reshape([2 if i == k else 1 for i in range(m)])
    return normalise(np.stack([g, -g]))


def write(logp, n, seed=0):
    p, u = np.exp(logp[0]).ravel().tolist(), np.random.default_rng(seed).random(n).tolist()
    x, c = bytearray(n), 0
    for t in range(n):
        w = 0 if u[t] < p[c] else 1
        x[t], c = w, 4 * w + (c >> 1)
    return np.frombuffer(x, np.uint8).astype(int)


def count(text, parts=200):
    w = 8 * text[:-3] + 4 * text[1:-2] + 2 * text[2:-1] + text[3:]
    d = (w == 3) * 1.0 - (w == 12)
    b = d[:len(d) // parts * parts].reshape(parts, -1).mean(1)
    return d.mean(), b.std() / parts ** 0.5