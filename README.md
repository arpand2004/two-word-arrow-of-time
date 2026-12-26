# Arrow of time in a two-word text generator

Code and data for the paper *Minimal mechanism for an arrow of time in a two-word text generator* by Arpan Dey (2026).

A generator writes text with only two words, A and B, and each new word depends on the last three. Its entropy production per word is exactly one force times one current,

```math
\sigma=\Phi\,[P(AABB)-P(BBAA)],\qquad \Phi=[L(ABA)-L(BBA)]-[L(AAB)-L(BAB)],
```

where $L$ is the log-odds of A against B after a given context. If every past word acts on $L$ on its own, $\Phi=0$ and the text has no arrow of time. This repository contains the checks of this result, its extension to longer memory, and the readings of $\Phi$ in 13 open language models.

## Organization of the files

| Folder or file | Content |
|---|---|
| `arrow.py` | The main program: force, current, entropy production, additive version, writing and counting text |
| `tables.py` | The 13 models with their exact versions, and functions that load the stored tables |
| `theory/` | Checks of the theorem and of the laws for longer memory |
| `language_models/` | Scripts that read the tables from the language models |
| `analysis/` | Tables and figures of the paper from the stored tables |
| `data/` | Log-odds tables of all models and word pairs, and the word list. See [data/README.md](data/README.md) |
| `results/` | Output of every script, and the figures |

## Requirements

You need Python 3.12 or newer. No language model is needed for this part. In the Terminal, inside the main folder:

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

```python
from arrow import *
from tables import *

pairs, tables = main_reading("Qwen3 1.7B", "with")      # "with" or "without" start token
g = tables[0]                                           # first pair: cereal, goat
print(pairs[0], force(g), current(g), force(g) * current(g), entropy_production(g))
```

All commands are run from the main folder. `bash run_all.sh` repeats every check, table and figure below in about 5 minutes on 4 processor cores and writes them to `results/`. The figures need a LaTeX installation for their labels.

| In the paper | Command | Output in `results/` |
|---|---|---|
| Table 1, Table 3, Sections 5.2 and 5.3, detection criteria (Appendix C) | `python -m analysis.memory3` | `memory3.txt` |
| Table 4 | `python -m analysis.variations` | `variations.txt` |
| Section 5.4, counting in written text | `python -m analysis.counting` | `counting.txt`, `counting.npz` |
| Section 5.5 | `python -m analysis.longer_memory` | `longer_memory.txt`, `longer_memory.npz` |
| Figures 1 to 5 | `python -m analysis.figures` | `fig1.pdf` to `fig5.pdf` |
| Theorem 1, three million random generators (Appendix B) | `python -m theory.check_theorem` | `check_theorem.txt` |
| Equations of Sections 3 and 4, one by one | `python -m theory.check_equations` | `check_equations.txt` |
| Leak laws, Eqs. (15) and (16), Section 4 | `python -m theory.leak_table` | `leak_table.txt` |
| Profiles whose leading leak vanishes (Appendix C) | `python -m theory.leak_zeros` | `leak_zeros.txt` |

`theory/second_program.py` computes the entropy production a second time from its definition, with any number of digits and without sharing code with `arrow.py`. The exact values behind Figure 2 are stored in `data/leak.npz`. Only to compute them again do you need a C++ compiler: `theory/leak.cpp` uses the quadmath library of `g++` and was compiled on Linux. The commands are at the top of `theory/leak_run.py`.

## Reading the language models again

This part is only needed to repeat the measurements. The main readings use [MLX](https://github.com/ml-explore) on an Apple computer and took about 5 hours on a MacBook Air M4 with 16 GB, plus the download of about 60 GB. The second readings use PyTorch.

```
pip install -r requirements-models.txt
python -m language_models.read_all memory3          # Table 3
python -m language_models.read_all memory4to8       # Section 5.5
python -m language_models.read_all variations       # Table 4
python -m language_models.second_library EleutherAI/pythia-70m-deduped     # one model at a time
```

New files go to the folder `new/` and do not replace the ones in `data/`. The models are downloaded from Hugging Face in the exact versions listed in `tables.py`.

The files in `data/` were made with earlier versions of these scripts. For the release the scripts were tidied and the model versions were fixed in the code; the versions used for the paper were read from the computer after the runs and are the same.

## Use of AI tools

The code was written with the help of Claude (Anthropic, Opus 5.6). The paper states in detail how AI tools were used.

## Licence

The code is under the MIT licence, see [LICENSE](LICENSE). If you use the code or the data, please cite the paper.