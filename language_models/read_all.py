import subprocess
import sys
from pathlib import Path
from tables import MODELS, CHAT

part, out = sys.argv[1], Path(sys.argv[2] if len(sys.argv) > 2 else "new") / {"variations": "memory3_variations"}.get(sys.argv[1], sys.argv[1])
if part == "memory3":
    jobs = [(name, 3, 1000, bits, None, "token") for _, name, _, bits in MODELS]
elif part == "memory4to8":
    jobs = [(name, m, 100, bits, None, "token") for _, name, _, bits in MODELS for m in range(4, 9)]
elif part == "variations":
    small, large, pythia = "Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B-Base", "EleutherAI/pythia-1.4b-deduped"
    named = lambda name, ending: name.split("/")[1] + "_" + ending
    jobs = [(name, 3, 1000, 16, named(name, "16"), "token") for name in (small, large, pythia)]
    jobs += [(name, 3, 1000, 32, named(name, "line"), "line") for name in (large, pythia)]
    jobs += [(name, 3, 1000, "4bit", named(name, "4bit"), "token") for name in (large, pythia)]
    jobs += [(CHAT[1], 3, 1000, 32, named(CHAT[1], "chat"), "base")]
else:
    sys.exit(__doc__)

failed = []
for model, m, pairs, bits, name, start in jobs:
    name = name or "%s_m%d_%s" % (model.split("/")[1], m, bits)
    if (out / (name + (".npz" if start == "line" else "_none.npz"))).exists():
        print(name, "already done")
        continue
    command = [sys.executable, "-m", "language_models.read_pairs", model, m, pairs, bits, out, "--name", name, "--start", start]
    if subprocess.run([str(c) for c in command]).returncode:
        failed.append(name)
print("Finished. Failed:", ", ".join(failed) or "none")