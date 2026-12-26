from multiprocessing.pool import ThreadPool
import subprocess
import sys
import numpy as np
from tables import DATA

STRENGTHS, PREFERENCES = np.geomspace(0.01, 2, 16), [0.0, 0.5]


def run(lines):
    r = subprocess.run([sys.argv[1]], input="\n".join(lines) + "\n", capture_output=True, text=True, check=True)
    return r.stdout.split()


if __name__ == "__main__":
    save = {"J": STRENGTHS, "h": PREFERENCES}
    with ThreadPool(4) as pool:
        for m in range(4, 9):
            a = np.random.default_rng([2026, m]).normal(size=(1000 if m <= 6 else 100, m))
            lines = ["%d %r %r " % (m, h, float(J)) + " ".join(repr(float(x)) for x in p) for h in PREFERENCES for J in STRENGTHS for p in a]
            parts = pool.map(run, [lines[i:i + 100] for i in range(0, len(lines), 100)], chunksize=1)
            save["a%d" % m] = a
            save["sigma%d" % m] = np.array([float(x) for p in parts for x in p]).reshape(2, 16, len(a))      # [h, J, profile]
            print("memory", m, "done", flush=True)
    np.savez(sys.argv[2] if len(sys.argv) > 2 else DATA / "leak.npz", **save)