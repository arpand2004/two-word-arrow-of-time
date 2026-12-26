# Data

All tables are NumPy `.npz` files with two arrays:

- `pairs`: the word pairs, first A, then B;
- `logits`: the output scores of the two words, with the axes `[pair, next word, newest word, ..., oldest word]`. Index 0 is A and 1 is B. The log-odds are `logits[:, 0] - logits[:, 1]`.

The arrays store the newest word first, while the paper writes contexts in reading order. The function `log_odds` in `arrow.py` returns the order of the paper.

File names contain the model, the memory (`m3` to `m8`) and the bits of the reading (16 or 32). Files that end in `_none` were read without the start token, all others with it.

| Folder or file | Content |
|---|---|
| `memory3/` | Main readings: 13 models, 1,000 pairs (865 for Pythia and Mamba), 26 files |
| `memory3_second_library/` | Second readings with PyTorch and 32 bits: the first 200 pairs of every model. `_full`: all 865 pairs of Pythia 2.8B. `_zeros`: the six cases of Qwen3 4B in which 16-bit rounding gave exactly zero |
| `memory3_variations/` | 16-bit numbers, 4-bit weights, a line break in place of the start token (`_line`), and the chat model |
| `memory4to8/` | Memory 4 to 8: 13 models, first 100 pairs (89 for Pythia and Mamba), 130 files |
| `leak.npz` | Exact entropy production of random additive generators (Figure 2). `J`, `h`: strengths and preferences; `a4` to `a8`: profiles; `sigma4` to `sigma8`: entropy production `[h, J, profile]` |
| `words.txt` | The 512 nouns from which the pairs are drawn |

The nouns are common, singular and concrete (rated at least 4.7 of 5 by Brysbaert, Warriner and Kuperman, Behav. Res. Methods 46, 904, 2014) and are single tokens in the Qwen and Llama tokenizers.
