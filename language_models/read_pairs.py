import argparse
import sys
import time
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from huggingface_hub import snapshot_download
from mlx_lm import load
from tables import DATA, COMMIT


def draw_pairs(n):
    words, r = (DATA / "words.txt").read_text().split(), np.random.default_rng(0)
    return [tuple(map(str, r.choice(words, 2, replace=False))) for _ in range(n)]


def contexts(m):
    return np.array(np.meshgrid(*[range(2)] * m, indexing="ij")).reshape(m, -1).T


def read(model, pairs, ids, m, front):
    ctx = contexts(m)
    out, step = np.zeros((len(pairs),) + (2,) * (m + 1)), max(1, 64 // len(ctx))
    for i in range(0, len(pairs), step):
        I = np.array([[ids[a], ids[b]] for a, b in pairs[i:i + step]])
        x = np.concatenate([w[ctx] for w in I])
        x = np.hstack([np.full((len(x), len(front)), front[0] if front else 0), x]).astype(int)
        y = np.array(model(mx.array(x))[:, -1].astype(mx.float32), dtype=float).reshape(len(I), len(ctx), -1)
        for k, w in enumerate(I):
            out[i + k][(slice(None),) + tuple(ctx[:, ::-1].T)] = y[k][:, w].T
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model"), p.add_argument("memory", type=int), p.add_argument("pairs", type=int)
    p.add_argument("bits", choices=["16", "32", "4bit"], help="4bit: weights rounded to 4 bits in groups of 64")
    p.add_argument("folder", type=Path)
    p.add_argument("--start", choices=["token", "line", "base"], default="token", help="line: a line break takes the place of the start token (no reading without it); base: <|endoftext|>, for the chat model")
    p.add_argument("--name", help="file name without ending")
    a = p.parse_args()

    path = snapshot_download(a.model, revision=COMMIT[a.model], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"])
    model, tok = load(path)
    model.set_dtype(mx.float16 if a.bits == "16" else mx.float32)
    if a.bits == "4bit":
        nn.quantize(model, group_size=64, bits=4)
    start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    if a.start == "line":
        start, = tok.encode("\n", add_special_tokens=False)
    if a.start == "base":
        start = tok.convert_tokens_to_ids("<|endoftext|>")

    pairs = draw_pairs(a.pairs)
    tokens = {w: tok.encode(" " + w, add_special_tokens=False) for q in pairs for w in q}
    pairs = [q for q in pairs if all(len(tokens[w]) == 1 for w in q)]          # both words must be single tokens
    ids = {w: t[0] for w, t in tokens.items()}
    a.folder.mkdir(parents=True, exist_ok=True)
    name = a.name or "%s_m%d_%s" % (a.model.split("/")[1], a.memory, a.bits)
    for front, ending in (([start], ""), ([], "_none"))[:1 if a.start == "line" else 2]:
        begin, out = time.time(), read(model, pairs, ids, a.memory, front)
        if not np.isfinite(out).all():
            sys.exit("The model returned numbers that are not finite. Nothing was saved.")
        np.savez(a.folder / (name + ending + ".npz"), logits=out, pairs=np.array(pairs))
        print("%s%s: %d pairs, %.0f s" % (name, ending, len(pairs), time.time() - begin), flush=True)