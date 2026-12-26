import sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from arrow import force, normalise
from tables import DATA, COMMIT, MODELS, STARTS, file_name

name, which = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "200"
folder = Path(sys.argv[3] if len(sys.argv) > 3 else "new/memory3_second_library")
label, large = next((l, b == 16) for l, n, _, b in MODELS if n == name)
tok = AutoTokenizer.from_pretrained(name, revision=COMMIT[name])
model = AutoModelForCausalLM.from_pretrained(name, revision=COMMIT[name], dtype="auto" if large else torch.float32, low_cpu_mem_usage=True).eval()
if large:
    stored = next(model.parameters()).dtype
    for module_name, module in model.named_modules():
        if not list(module.children()) and ".layers." not in module_name:
            module.float()
    for layer in (model.gpt_neox if hasattr(model, "gpt_neox") else model.model).layers:
        layer.register_forward_pre_hook(lambda layer, x: (layer.float(), None)[1])
        layer.register_forward_hook(lambda layer, x, y: (layer.to(stored), None)[1])

start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
ctx = np.array(np.meshgrid(*[range(2)] * 3, indexing="ij")).reshape(3, -1).T              # oldest word first
folder.mkdir(parents=True, exist_ok=True)
for ending, front in zip(STARTS.values(), ([start], [])):
    z = np.load(DATA / "memory3" / (file_name(label, 3, "with") + ending + ".npz"))
    forces = lambda logits: np.array([force(normalise(f)) for f in logits])
    first = forces(z["logits"])
    keep = {"200": np.arange(200), "all": np.arange(len(first)), "zeros": np.where(first == 0)[0]}[which]
    pairs, out = z["pairs"][keep], np.zeros((len(keep), 2, 2, 2, 2))
    ids = np.array([[tok.encode(" " + str(w), add_special_tokens=False)[0] for w in p] for p in pairs])
    for i in range(0, len(ids), 25):
        x = np.concatenate([w[ctx] for w in ids[i:i + 25]])
        x = np.hstack([np.full((len(x), len(front)), start), x]).astype(int)
        with torch.no_grad():
            y = model(torch.tensor(x), use_cache=False).logits[:, -1].double().numpy()
        for k, scores in enumerate(y.reshape(-1, 8, y.shape[-1])):
            out[i + k][(slice(None),) + tuple(ctx[:, ::-1].T)] = scores[:, ids[i + k]].T
    np.savez(folder / (name.split("/")[1] + {"200": "", "all": "_full", "zeros": "_zeros"}[which] + ending + ".npz"), logits=out, pairs=pairs)
    change = abs(forces(out) - first[keep])
    print("%s%s: %d pairs, change of Phi: median %.1e, largest %.1e" % (name, ending, len(keep), np.median(change), change.max()), flush=True)