import numpy as np
from tables import *

ROWS = [("16-bit numbers", "Qwen3 0.6B", "Qwen3-0.6B-Base_16"), ("16-bit numbers", "Qwen3 1.7B", "Qwen3-1.7B-Base_16"), ("16-bit numbers", "Pythia 1.4B", "pythia-1.4b-deduped_16"),
        ("4-bit weights", "Qwen3 1.7B", "Qwen3-1.7B-Base_4bit"), ("4-bit weights", "Pythia 1.4B", "pythia-1.4b-deduped_4bit"),
        ("line break", "Qwen3 1.7B", "Qwen3-1.7B-Base_line"), ("line break", "Pythia 1.4B", "pythia-1.4b-deduped_line"), ("chat model", "Qwen3 1.7B", "Qwen3-1.7B_chat")]
print("median |change of Phi| and share of pairs with another sign, with / without start token")
for text, label, name in ROWS:
    out = []
    for start, ending in STARTS.items():
        file = DATA / "memory3_variations" / (name + ending + ".npz")
        if file.exists():
            (p, a), (q, b) = load(file), main_reading(label, start)
            assert p == q
            a, b = forces(a), forces(b)
            out.append((np.median(abs(a - b)), 100 * (a * b < 0).mean()))
    print("%-15s %-12s %s   %s" % (text, label, " / ".join("%.3f" % v[0] for v in out), " / ".join("%.1f%%" % v[1] for v in out)))