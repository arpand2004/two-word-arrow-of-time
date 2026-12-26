from pathlib import Path
import numpy as np
from arrow import normalise, force

DATA = Path(__file__).resolve().parent / "data"
RESULTS = Path(__file__).resolve().parent / "results"

# name in the paper, name on Hugging Face, commit of the files used, bits of the main reading
MODELS = [
    ("Pythia 70M", "EleutherAI/pythia-70m-deduped", "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c", 32),
    ("Pythia 160M", "EleutherAI/pythia-160m-deduped", "582159a2dfe3e712a8d47ae83dec95ae3bde8e7e", 32),
    ("Pythia 410M", "EleutherAI/pythia-410m-deduped", "c4fc8d586d62df497f1f9b69d66d3ca419992d3e", 32),
    ("Pythia 1B", "EleutherAI/pythia-1b-deduped", "7199d8fc61a6d565cd1f3c62bf11525b563e13b2", 32),
    ("Pythia 1.4B", "EleutherAI/pythia-1.4b-deduped", "554d9c1bae3877f740aece41feb90f912cf9fedc", 32),
    ("Pythia 2.8B", "EleutherAI/pythia-2.8b-deduped", "7d977fed8c4ce9649816af8cd5fe36a639cbe5b2", 16),
    ("Qwen3 0.6B", "Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd", 32),
    ("Qwen3 1.7B", "Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1", 32),
    ("Qwen3 4B", "Qwen/Qwen3-4B-Base", "906bfd4b4dc7f14ee4320094d8b41684abff8539", 16),
    ("OLMo 2 1B", "allenai/OLMo-2-0425-1B", "a1847dff35000b4271fa70afc5db10fd29fedbdf", 32),
    ("SmolLM3 3B", "HuggingFaceTB/SmolLM3-3B-Base", "d78a42f79198603e614095753484a04c10c2b940", 16),
    ("Mamba 130M", "state-spaces/mamba-130m-hf", "1e76775f628fbf1350fbe4dbb3d971ba64af25a1", 32),
    ("Mamba 1.4B", "state-spaces/mamba-1.4b-hf", "6e46eae61c27280517feef46f536d16b91076f08", 32),
]
CHAT = ("Qwen3 1.7B chat", "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", 32)
COMMIT = {name: commit for _, name, commit, _ in MODELS + [CHAT]}
STARTS = {"with": "", "without": "_none"}            # start token -> ending of the file name


def file_name(label, memory, start):
    name, bits = next((n, b) for l, n, _, b in MODELS if l == label)
    return "%s_m%d_%d%s" % (name.split("/")[1], memory, bits, STARTS[start])


def load(path):
    z = np.load(path)
    return [tuple(map(str, p)) for p in z["pairs"]], [normalise(f) for f in z["logits"]]


def main_reading(label, start, memory=3):
    return load(DATA / ("memory3" if memory == 3 else "memory4to8") / (file_name(label, memory, start) + ".npz"))


def second_reading(label, start, full=False):
    name = next(n for l, n, _, _ in MODELS if l == label).split("/")[1]
    return load(DATA / "memory3_second_library" / (name + ("_full" if full else "") + STARTS[start] + ".npz"))


def forces(tables):
    return np.array([force(t) for t in tables])


def threshold(label):
    change = []
    for start in STARTS:
        a, b = forces(main_reading(label, start)[1][:200]), forces(second_reading(label, start)[1])
        change.append(np.median(abs(a - b)))
    return 10 * max(change)